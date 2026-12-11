#define TOML_IMPLEMENTATION
#define SCHED_PRIORITY 70
#include "heimdallr.h"
#include "ddspc_snapshot.hpp"
#include "ddspc_tuning.hpp"
#include "ft_telemetry.hpp"
#include <math.h>
#include <unistd.h>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/file.h>
#include <pthread.h>
// Commander struct definitions for json. This is in a separate file to keep the main code clean.
#include "commander_structs.h"
using namespace std::complex_literals;
extern "C" {
#include <b64/cencode.h> // Base64 encoding, in C so Frantz can see how it works.
}
//----------Globals-------------------
// The input configuration
toml::table config;

// Servo parameters. These are the parameters that will be adjusted by the commander
LocalSettings settings;
std::unique_ptr<heimdallr_ddspc::SnapshotWriter> ddspc_snapshot_writer;
ControlU control_u;
ControlA control_a;
Baselines baselines;
Bispectrum bispectra_K1[N_CP];
Bispectrum bispectra_K2[N_CP];
heimdallr_ft::Ring ft_telemetry;

// Generally, we either work with beams or baselines, so have a separate lock for each.
std::mutex baseline_mutex, beam_mutex;

std::atomic<bool> zero_offload=false; // Atomic variable to zero the dl_offload

//The forward Fourier transforms
ForwardFt *K1ft, *K2ft;

// Offload globals
bool keep_offloading = true;
Eigen::Vector4d search_offset = Eigen::Vector4d::Zero();

nlohmann::json ddspc_command(std::string action, nlohmann::json value) {
    std::lock_guard<std::mutex> lock(settings.mutex);
    const auto* active = settings.ddspc_active_valid &&
                                 settings.s.servo_mode == SERVO_DDSPC
                             ? &settings.ddspc_active
                             : nullptr;
    if (action == "freeze") {
        const auto time_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                 std::chrono::system_clock::now().time_since_epoch())
                                 .count();
        heimdallr_ddspc::queue_freeze_request(
            settings.s.servo_mode, SERVO_DDSPC, active, value,
            settings.ddspc_freeze_status, time_ns, settings.servo_transitions,
            settings.next_servo_transition,
            settings.servo_transition_generation);
        return heimdallr_ddspc::status_json(
            settings.ddspc_configured, active, &settings.ddspc_freeze_status);
    }
    return heimdallr_ddspc::execute_command(settings.ddspc_configured, active,
                                            action, value,
                                            &settings.ddspc_freeze_status,
                                            settings.s.servo_mode == SERVO_OFF);
}

IMAGE DMs[N_TEL];
IMAGE master_DMs[N_TEL];


// Utility functions

// Based on https://sourceforge.net/p/libb64/git/ci/master/tree/examples/c-example1.c
// If bandwith is an issue, we could compress the data before encoding it.
std::string encode(const char* input, unsigned int size)
{
	/* set up a destination buffer large enough to hold the encoded data */
    // print the size of the input
	char* output = (char*)malloc(size*2); /* large enough */
	/* keep track of our encoded position */
	char* c = output;
	/* store the number of bytes encoded by a single call */
	int cnt = 0;
	/* we need an encoder state */
	base64_encodestate s;
	
	/*---------- START ENCODING ----------*/
	/* initialise the encoder state */
	base64_init_encodestate(&s);
	/* gather data from the input and send it to the output */
	cnt = base64_encode_block(input, size, c, &s);
	c += cnt;
	/* since we have encoded the entire input string, we know that 
	   there is no more input data; finalise the encoding */
	cnt = base64_encode_blockend(c, &s);
	c += cnt;
	/*---------- STOP ENCODING  ----------*/
	
    /* we want to convert to a C++ string, so null-terminate */
	*c = 0;
    // Convert the char* to a string
    std::string output_str(output);

    // Free the memory
    free(output);

    return output_str;
}

//----------commander functions from here---------------
static void record_servo_transition_locked(int mode, const char* trigger) {
    const auto time_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::system_clock::now().time_since_epoch())
                             .count();
    heimdallr_ddspc::record_servo_transition(
        settings.s.servo_mode, mode, trigger, settings.ddspc_configured,
        time_ns, settings.servo_transitions, settings.next_servo_transition,
        settings.servo_transition_generation);
}

void linear_search(uint beam, double start, double stop, double rate, uint search_dt_ms, double search_snr_threashold) {
    if ((beam > N_TEL) || (beam == 0)) {
        info("Beam number (arg 0) out of range (1 to %d)", N_TEL);
        return;
    }
    // Set the delay line to the start position
    set_delay_line(beam, start);
    usleep(DELAY_MOVE_USEC); // Wait for the delay line to move
    // Set the SNR values to zero.
    baseline_mutex.lock();
    baselines.gd_snr = Eigen::VectorXd::Zero(N_BL); 
    baselines.pd_snr = Eigen::VectorXd::Zero(N_BL);
    baseline_mutex.unlock();

    // Start the search.
    start_search(beam, start,  stop, rate, search_dt_ms, search_snr_threashold);
    info("Starting search for beam %u from %g to %g at rate %g",
        beam, start, stop, rate);
    return;
}

// Set the servo mode
void set_servo_mode(std::string mode) {
    int next_mode;
    if (mode == "off") {
        next_mode = SERVO_OFF;
    } else if (mode == "simple") {
        next_mode = SERVO_SIMPLE;
    } else if (mode == "fight") {
        next_mode = SERVO_FIGHT;
    } else if (mode == "lacour") {
        next_mode = SERVO_LACOUR;
    } else if (mode == "ddspc") {
        next_mode = SERVO_DDSPC;
    } else if (mode == "on") {
        // "on" means lacour with nested offload
        next_mode = SERVO_LACOUR;
    } else {
        info("Servo mode not recognised");
        return;
    }
    {
        std::lock_guard<std::mutex> lock(settings.mutex);
        if (mode == "on" || mode=="ddspc") {
            if (settings.s.offload_mode == OFFLOAD_MOD) {
                end_modulation();
            }
            control_u.dl_offload.setZero();
            settings.s.offload_mode = OFFLOAD_NESTED;
        }
        record_servo_transition_locked(next_mode, "servo");
    }
    const bool preserve_dm_piston = next_mode == SERVO_DDSPC;
    // Reset the control_u parameters
    control_u.dl.setZero();
    control_u.piezo.setZero();
    if (!preserve_dm_piston) {
        control_u.dm_piston.setZero();
    }
    control_u.search_Nsteps=0;
    info("Servo mode updated to %d", next_mode);
    return;
}

// Set the offload time
void set_offload_time(uint time) {
    settings.mutex.lock();
    if (time < 10 || time > 10000) {
        info("Offload time out of range (0.01 to 10s)");
        settings.mutex.unlock();
        return;
    }
    settings.s.offload_time_ms = time;
    settings.mutex.unlock();
     info("Offload time updated to %u ms", settings.s.offload_time_ms);
    return;
}

// Set the offload mode
std::string set_offload_mode(std::string mode) {
    if ((mode != "off") && (settings.s.delay_line_type == "off")) {
        error("Can not set offload mode when delay line type is ""off"".");
        return "ERROR: Can not set offload mode when delay line type is ""off"".";
    }
    // Irrespective of the offload mode, we want to zero 
    // the modulation offload as a starting point.
    mod_offload.setZero();
    settings.mutex.lock();
    if (settings.s.offload_mode == OFFLOAD_MOD) {
        // If we are currently in modulation mode, zero 
        // the modulation.
        end_modulation();
    }
    if (mode == "off") {
        settings.s.offload_mode = OFFLOAD_OFF;
    } else if ((mode == "nested") || (mode == "nest")) {
        settings.s.offload_mode = OFFLOAD_NESTED;
        // Reset the offload to zero.
        control_u.dl_offload.setZero();
    } else if (mode == "gd") {
        settings.s.offload_mode = OFFLOAD_GD;
        record_servo_transition_locked(SERVO_OFF, "offload gd");
    } else if (mode == "mod") {
        record_servo_transition_locked(SERVO_OFF, "offload mod");
        start_modulation();
        settings.s.offload_mode = OFFLOAD_MOD;
    } else if ((mode == "man") || (mode =="manual")) {
        settings.s.offload_mode = OFFLOAD_MANUAL;
    } else {
         info("Offload mode not recognised");
        settings.mutex.unlock();
        return "ERROR: Offload mode not recognised";
    }
    settings.mutex.unlock();
    control_u.search_Nsteps=0;
    return "OK";
}

// Set the delay line offsets (from the servo loop)
void set_search_offset(std::vector<double> offset_in_microns) {
    for (uint i = 0; i < N_TEL; i++) {
        if (i < offset_in_microns.size()) {
            search_offset(i) = offset_in_microns[i];
        } else {
            search_offset(i) = 0.0;
        }
    }
     info("Search offset updated to %s", log_stringify(search_offset.transpose()).c_str());
}

// Get the delay line offsets (from the servo loop)
std::vector<double> get_search_offset(void) {
    std::vector<double> offsets(N_TEL);
    for (uint i = 0; i < N_TEL; i++) {
        offsets[i] = search_offset(i);
    }
    return offsets;
}

// EncodedImage  // std::string
EncodedImage get_ps(std::string filter) {
    // We get the power spectrum for one filter. This is a 2D array.
    // !!!! Warning: This is not thread-safe - we could have a mutex
    // for each filter, but that would be overkill for now.

    ForwardFt *ft;
    bool instantaneous=false;
    std::string encoded_ps;
    if (filter == "K1") {
        ft = K1ft;
    } else if (filter == "K2") {
        ft = K2ft;
    } else if (filter == "K1i") {
        ft = K1ft;
        instantaneous=true;
    } else if (filter == "K2i") {
        ft = K2ft;
        instantaneous=true;
    } else {
        throw std::runtime_error("Filter not recognised - please edit this code for a better error response");
    }
    unsigned int sz_in_bytes = ft->subim_sz * (ft->subim_sz / 2 + 1) * sizeof(double);
    // Encoding doesn't over-write the array, so pass directly to encode.
    if (instantaneous){
        encoded_ps = encode((char*)ft->power_spectra[ft->ps_index], sz_in_bytes);
    } else {
        encoded_ps = encode((char*)ft->power_spectrum, sz_in_bytes);
    }
    EncodedImage ei = {ft->subim_sz, ft->subim_sz / 2 + 1, "double", encoded_ps};
    return ei; //encoded_ps;  
}

// Set the phase delay gain.
void set_gain(double gain) {
    settings.mutex.lock();
    settings.s.kp = gain;
    settings.mutex.unlock();
}

// Set the Group Delay integral gain. This has different meanings for different 
// servo loop types.
void set_ggain(double gain) {
    settings.mutex.lock();
    settings.s.gd_gain = gain / baselines.n_gd_boxcar;
    settings.mutex.unlock();
}

// Set the offload gain for 'offload "gd"' mode.
void set_offload_gd_gain(double gain) {
    settings.mutex.lock();
    settings.s.offload_gd_gain = gain;
    settings.mutex.unlock();
}

// Set the delay line type (doesn't have to be the main delay lines via RMN)
void set_delay_line_type(std::string type) {
    static const std::set<std::string> valid_types = {"piezo", "hfo", "rmn", "off"};
    if (valid_types.count(type)) {
        settings.mutex.lock();
        settings.s.delay_line_type = type;
        settings.mutex.unlock();
        initialize_delay_line(type);
         info("Delay line type updated to %s", settings.s.delay_line_type.c_str());
    } else {
         info("Delay line type not recognised: %s", type.c_str());
    } 
}

// A wrapper for set_delay_lines that takes 4 doubles as input.
std::string set_delay_lines_wrapper(double delay1=0.0, double delay2=0.0, double delay3=0.0, double delay4=0.0) {
    if (settings.s.offload_mode == OFFLOAD_OFF) return "ERROR: Offloads off. Set to manual to use the dls command.";
    Eigen::Vector4d delays = Eigen::Vector4d::Zero();
    delays(0) = delay1;
    delays(1) = delay2;
    delays(2) = delay3;
    delays(3) = delay4;
    set_delay_lines(delays);
    // Lock the beam mutex
    beam_mutex.lock();
    control_u.search_Nsteps = 0;
    beam_mutex.unlock();
    return "OK";
}


// Add setter functions for thresholds
void set_gd_threshold(double val) { 
    settings.mutex.lock();
    settings.s.gd_threshold = val; 
    settings.mutex.unlock();
}
void set_pd_threshold(double val) { 
    settings.mutex.lock();
    settings.s.pd_threshold = val; 
    settings.mutex.unlock();
}
void set_gd_search_reset(double val) { 
    settings.mutex.lock();
    settings.s.gd_search_reset = val; 
    settings.mutex.unlock();
}

Status get_status() {
    Status status;
    // Get the status of the system. This is a simple struct with the
    // values we want to send back to the commander.
    // We have to initialise everything to zero or we get a core dump!
    // !!! Should also truncate number of decimals.
    status.gd_bl = std::vector<double>(N_BL);
    status.pd_bl = std::vector<double>(N_BL);
    status.gd_tel = std::vector<double>(N_TEL);
    status.pd_tel = std::vector<double>(N_TEL);
    status.gd_snr = std::vector<double>(N_BL);
    status.pd_snr = std::vector<double>(N_BL);
    status.v2_K1 = std::vector<double>(N_BL);
    status.v2_K2 = std::vector<double>(N_BL);
    status.closure_phase_K1 = std::vector<double>(N_CP);
    status.closure_phase_K2 = std::vector<double>(N_CP);
    status.dl_offload = std::vector<double>(N_TEL);
    status.dm_piston = std::vector<double>(N_TEL);
    //status.gd_phasor_real = std::vector<double>(N_BL);
    //status.gd_phasor_imag = std::vector<double>(N_BL);
    status.test_ix = control_u.test_ix;
    status.test_n = control_u.test_n;
    status.itime = control_u.itime;

    // Now fill these in with the values from the control structures.
    for (int i = 0; i < N_BL; i++) {
        status.gd_bl[i] = std::round(baselines.gd(i)* 1000.0)/1000.0;
        status.pd_bl[i] = std::round(baselines.pd(i)* 1000.0)/1000.0;
        status.gd_snr[i] = std::round(baselines.gd_snr(i)* 100.0)/100.0;
        status.pd_snr[i] = std::round(baselines.pd_snr(i)* 100.0)/100.0;
        status.v2_K1[i] = std::round(baselines.v2_K1(i)* 10000.0)/10000.0;
        status.v2_K2[i] = std::round(baselines.v2_K2(i) * 10000.0)/10000.0;
        //status.pd_av[i] = std::round(baselines.pd_av(i)* 1000.0)/1000.0; //Not needed anymore !!!
        //status.pd_av_filtered[i] = std::round(baselines.pd_av_filtered(i)* 1000.0)/1000.0; //Not needed anymore !!!
        //status.gd_phasor_real[i] = std::round(std::real(baselines.gd_phasor(i))* 10.0)/10.0;
        //status.gd_phasor_imag[i] = std::round(std::imag(baselines.gd_phasor(i))* 10.0)/10.0;
    }
    for (int i = 0; i < N_TEL; i++) {
        status.gd_tel[i] = std::round(control_a.gd(i)* 1000.0)/1000.0;
        status.pd_tel[i] = std::round(control_a.pd(i)* 1000.0)/1000.0;
        status.dm_piston[i] = std::round(control_u.dm_piston(i)* 1000.0)/1000.0;
        status.dl_offload[i] = std::round(next_offload(i)* 1000.0)/1000.0; // not the offload increment, but the total offload!
    }
    for (int i = 0; i < N_CP; i++) {
        status.closure_phase_K1[i] = std::round(bispectra_K1[i].closure_phase* 1000.0)/1000.0;
        status.closure_phase_K2[i] = std::round(bispectra_K2[i].closure_phase* 1000.0)/1000.0;
    }
    status.locked = control_u.fringe_found;
    status.num_ft_frames_missed = nerrors + K1ft->nerrors + K2ft->nerrors;
    // Count modulo 10000. This is mostly to look for skipped 
    // frames. 
    status.cnt = ft_cnt % 10000; 
    return status;
}

template <std::size_t N>
std::array<double, N> rounded_telemetry(const std::array<double, N>& values,
                                        double scale) {
    std::array<double, N> rounded{};
    for (std::size_t i = 0; i < N; ++i) {
        rounded[i] = std::round(values[i] * scale) / scale;
    }
    return rounded;
}

nlohmann::json get_ft_telemetry(std::uint64_t stream_id,
                                std::uint32_t after_seq,
                                std::uint32_t limit) {
    const auto batch = ft_telemetry.read_since(stream_id, after_seq, limit);
    nlohmann::json rows = nlohmann::json::array();
    for (const auto& row : batch.rows) {
        rows.push_back({
            {"seq", row.seq},
            {"cnt", row.cnt},
            {"servo_mode", row.servo_mode},
            {"is_ddspc_exploring", row.is_ddspc_exploring},
            {"time_ns", row.time_ns},
            {"gd_snr", rounded_telemetry(row.gd_snr, 100.0)},
            {"pd_snr", rounded_telemetry(row.pd_snr, 100.0)},
            {"gd_bl", rounded_telemetry(row.gd_bl, 1000.0)},
            {"pd_tel", rounded_telemetry(row.pd_tel, 1000.0)},
            {"gd_tel", rounded_telemetry(row.gd_tel, 1000.0)},
            {"dm_piston", rounded_telemetry(row.dm_piston, 1000.0)},
        });
    }
    return {
        {"stream_id", batch.stream_id},
        {"oldest_seq", batch.oldest_seq},
        {"latest_seq", batch.latest_seq},
        {"overrun", batch.overrun},
        {"reset", batch.reset},
        {"dropped_total", batch.dropped_total},
        {"rows", std::move(rows)},
    };
}

Settings get_settings() {
    // Fill in the few unusual parameters.
    settings.mutex.lock();
    settings.s.n_gd_boxcar = baselines.n_gd_boxcar;
    settings.s.search_delta = control_u.search_delta;
    settings.s.search_offset = {search_offset(0), search_offset(1), search_offset(2), search_offset(3)};
    settings.mutex.unlock();
    return settings.s;
}
    
void test(uint beam, double value, int n) {
    // This is a test function that sets the DM piston to a value
    // and then waits for n seconds.
    if ((beam > N_TEL) || beam==0) {
         info("Beam number (arg 0) out of range (1 to %d)", N_TEL - 1);
        return;
    }
    beam_mutex.lock();
    control_u.test_beam = beam - 1; // Convert to zero-indexed
    control_u.test_value = value;
    control_u.test_n = n;
    control_u.test_ix = 0;
    beam_mutex.unlock();   
}

// Zero the Group Delay offsets, once a fringe peak is found.
void zero_gd_offsets(void){
    baseline_mutex.lock();
    for (int bl=0; bl<N_BL; bl++)
        // Set the offsets to the group delay
        baselines.gd_phasor_offset(bl) = std::conj(baselines.gd_phasor(bl)); 
    baseline_mutex.unlock();
}

// Return the phasor offsets for all baselines to 3 decimal places
std::vector<double> get_gd_toml_offsets(void){
    std::vector<double> gd_offsets(6);
    baseline_mutex.lock();
    for (int bl=0;bl<N_BL; bl++)
        gd_offsets[bl] = std::round(std::arg(baselines.gd_phasor_offset(bl)) * gd_to_K1 * 1000)/1000.0;
    baseline_mutex.unlock();
    return gd_offsets;
}

// Set the parameters for the default fringe search. 
void set_search_params(double delta, uint turnaround){
    if (delta <= 0.0 || delta > 10.0){
         info("Search delta out of range (0.0 to 10.0 microns)");
        return;
    }
    if (turnaround < 1 || turnaround > 1000){
         info("Search turnaround out of range (1 to 1000 steps)");
        return;
    }
    beam_mutex.lock();
    control_u.search_delta = delta;
    control_u.steps_to_turnaround = turnaround;
    control_u.search_Nsteps = 0;
    beam_mutex.unlock();
     info("Search parameters updated: delta = %g microns, turnaround = %u steps", delta, turnaround);
}

bool foreground_in_place = false;

// state==1: apply offsets, state==0: reverse offsets
void set_foreground(int state) {
    static const Eigen::Vector4d fg_offset(-600.0, -200.0, 200.0, 600.0);
    if (state == 1 && !foreground_in_place) {
        if (settings.s.offload_mode == OFFLOAD_OFF) settings.s.offload_mode=OFFLOAD_MANUAL;
        add_to_delay_lines(fg_offset);
        foreground_in_place = true;
        
    } else if (state == 0 && foreground_in_place) {
    	if (settings.s.offload_mode == OFFLOAD_MANUAL) settings.s.offload_mode=OFFLOAD_OFF;
        add_to_delay_lines(-fg_offset);
        foreground_in_place = false;
    }
}

void delay_line_relative_move(double dl_move1, double dl_move2, double dl_move3, double dl_move4) {
    // Move the delay lines by a relative amount
    Eigen::Vector4d dl_move(dl_move1, dl_move2, dl_move3, dl_move4);
    add_to_delay_lines(dl_move);
}

void tweak_gd_offsets(double offset1, double offset2, double offset4) {
    // Add offsets to beams 1,2 and 4, then project onto baseline space
    Eigen::Vector4d tel_offsets = Eigen::Vector4d::Zero();
    tel_offsets(0) = offset1;
    tel_offsets(1) = offset2;
    tel_offsets(3) = offset4;
    Eigen::Matrix<double, N_BL, 1> bl_offsets = M_lacour * tel_offsets;
    baseline_mutex.lock();
    for (int bl = 0; bl < N_BL; bl++) {
        baselines.gd_phasor_offset(bl) *= std::exp(-1.0i * bl_offsets(bl));
    }
    baseline_mutex.unlock();
}

void set_gd_offsets(double offset1, double offset2, double offset4) {
    // Set offsets to beams 1, 2, and 4, then project onto baseline space
    Eigen::Vector4d tel_offsets = Eigen::Vector4d::Zero();
    tel_offsets(0) = offset1;
    tel_offsets(1) = offset2;
    tel_offsets(3) = offset4;
    Eigen::Matrix<double, N_BL, 1> bl_offsets = M_lacour * tel_offsets;
    baseline_mutex.lock();
    for (int bl = 0; bl < N_BL; bl++) {
        baselines.gd_phasor_offset(bl) = std::exp(-1.0i * bl_offsets(bl));
    }
    baseline_mutex.unlock();
}

// Set which beams are active (1=active, 0=inactive)
void beams_active(int b1, int b2, int b3, int b4) {
    beam_mutex.lock();
    if (b1==1) 
    	control_u.beams_active(0) = 1; 
    else 
    	control_u.beams_active(0) = 0;
    if (b2==1) 
    	control_u.beams_active(1) = 1; 
    else 
    	control_u.beams_active(1) = 0;
    if (b3==1) 
    	control_u.beams_active(2) = 1; 
    else 
    	control_u.beams_active(2) = 0;
    if (b4==1) 
    	control_u.beams_active(3) = 1; 
    else 
    	control_u.beams_active(3) = 0;
    beam_mutex.unlock();
    std::ostringstream stream;
    stream << "Active beams updated to: ";
    for (uint i = 0; i < N_TEL; i++) {
        stream << control_u.beams_active(i) << " ";
    }
     info("%s", stream.str().c_str());
}

void set_itime(double itime) {
    // Set the integration time in seconds
    if ((itime < 0) || itime>1000) {
         info("Target integration time out of range (0 to 1000)");
        return;
    }
    beam_mutex.lock();
    control_u.itime = 0;
    beam_mutex.unlock();
    settings.mutex.lock();
    settings.s.target_itime=itime;
    settings.mutex.unlock();
     info("New integration started for a total time of %g", itime);
}

std::string expstatus(void){
    if (control_u.itime < settings.s.target_itime) return "integrating";
    return "success";
}

std::string set_gd_boxcar(int n){
    if (n<1 || n>1000) return "ERROR: Boxcar out of range (1 to 1000)";
    baseline_mutex.lock();
    baselines.set_gd_boxcar(n);
    baseline_mutex.unlock();
    // Update the gd_gain to keep the same overall gain.
    settings.mutex.lock();
    settings.s.gd_gain = settings.s.gd_gain * (double)baselines.n_gd_boxcar / (double)n;
    settings.mutex.unlock();
    return "OK";
}

std::string default_gains(void){
    // Lets move maxmum of 70% of the way to the target in the maximum of
    // the gd_boxcar time and the offload_time.
    double offloads_per_gd_boxcar = 0.001 * settings.s.offload_time_ms / (baselines.n_gd_boxcar * control_u.dit);
    if (control_u.nbreads > 1) offloads_per_gd_boxcar /= control_u.tsig_len; 
    // Ensure not larger than 1
    offloads_per_gd_boxcar = std::min(offloads_per_gd_boxcar, 1.0);
    settings.mutex.lock();
    settings.s.offload_gd_gain = 0.7 * offloads_per_gd_boxcar;     
    settings.mutex.unlock();
    // Also set the search_delta so that in the gd_boxcar time,
    // we move no more than the coherence length/6, with 
    // the coherence length equal to ~20 microns.
    set_search_params(20.0/6.0*offloads_per_gd_boxcar, control_u.steps_to_turnaround);

    return "OK";
}

std::string set_dit(double dit){
    if (dit > 0.05) return "ERROR: DIT out of range (<0.05 seconds)";
    // Set the dit in the control structure
    control_u.dit = dit;
    return "OK";
}

std::string set_bad_pixels(std::vector<unsigned int> k1x, std::vector<unsigned int> k1y,
                          std::vector<unsigned int> k2x, std::vector<unsigned int> k2y) {
    // Set the bad pixels in the Fourier transform structures
    // Check that the input vectors are valid
    if (k1x.size() != k1y.size() || k2x.size() != k2y.size()) {
        return "ERROR: Bad pixel input vectors must have the same size";
    }
    // Check that the pixel coordinates are valid. They have to be smaller than subim_sz
    for (size_t i = 0; i < k1x.size(); i++) {
        if (k1x[i] >= K1ft->subim_sz || k1y[i] >= K1ft->subim_sz) {
                return "ERROR: Bad pixel coordinates out of range for K1";
        }
    }
    for (size_t i = 0; i < k2x.size(); i++) {
        if (k2x[i] >= K2ft->subim_sz || k2y[i] >= K2ft->subim_sz) {
                return "ERROR: Bad pixel coordinates out of range for K2";
        }
    }
    // Set the bad pixels
    K1ft->set_bad_pixels(k1x, k1y);
    K2ft->set_bad_pixels(k2x, k2y);
    return "OK";
}

std::string set_fixed_dl(int value) {
    if (value < 0 || value > 4) 
      return "ERROR: Fixed delay line value out of range (0 for none, or delay lines 1 to 4)";
    settings.mutex.lock();
    settings.s.fixed_dl = value;
    settings.mutex.unlock();
    return "OK";
}

EncodedImage get_baseline_image(std::string filter, int baseline) {
    // Get the baseline image for one filter. This is a 2D array.
    ForwardFt *ft;
    if (filter == "K1") {
        ft = K1ft;
    } else if (filter == "K2") {
        ft = K2ft;
    } else {
        throw std::runtime_error("Filter not recognised - please edit this code for a better error response");
    }
    if (baseline < 0 || baseline >= N_BL) {
        throw std::runtime_error("Baseline number out of range");
    }
    unsigned int sz_in_bytes = ft->rft_sz * ft->rft_sz * sizeof(float);
    ft->baseline_power_mutex.lock();
    std::string encoded_image = encode((char*)ft->baseline_power_avg[baseline], sz_in_bytes);
    EncodedImage ei = {ft->rft_sz, ft->rft_sz, "float", encoded_image};
    ft->baseline_power_mutex.unlock();
    return ei;  
}

COMMANDER_REGISTER(m)
{
    using namespace commander::literals;

    // You can register a function or any other callable object as
    // long as the signature is deductible from the type.
    m.def("linear_search", linear_search, "Execute a linear fringe search on a single beam (1,2,3 or 4)", 
        commander::arg("beam", "Beam number from 1 to 4."),
        commander::arg("start", "Search start position in micrometres."),
        commander::arg("stop", "Search stop position in micrometres."),
        commander::arg("rate", "Delay-line rate used during the search.", 1.0),
        commander::arg("search_dt_ms", "Interval between search measurements in milliseconds.", 200),
        commander::arg("search_snr_threshold", "SNR threshold that completes the search.", 10.0));
    m.def("get_ps", get_ps, "Get the power spectrum in 2D",
        commander::arg("filter", "Spectral filter, either 'K1' or 'K2'.", "K1"));
    m.def("get_search_offset", get_search_offset, "Get the search offset in microns");
    m.def("get_gd_toml_offsets", get_gd_toml_offsets, "Get the GD phasor offsets for all baselines in microns, to 3 decimal places");
    m.def("servo", set_servo_mode, "Set the servo mode",
        commander::arg("mode",
            "One of 'off', 'simple', 'fight', 'lacour', 'ddspc', or 'on'.\n"
            "`servo \"ddspc\"` selects DDSPC and enables nested offload. "
            "Entering DDSPC starts a fresh run with the staged tuning profile; "
            "repeating this command while already in DDSPC does not apply staged changes.\n"
            "Use `servo \"off\"` before configuring and re-entering DDSPC. "
            "Offload is controlled separately; use `offload \"off\"` to stop it.", "off"));
    m.def("ddspc", ddspc_command,
        "Get or stage DDSPC tuning, or freeze the active run. "
        "Returns JSON with configured, active, and runtime status.",
        commander::arg("action",
            "Enter these examples in the Heimdallr text client. "
            "Numeric values illustrate syntax; read the current profile with `ddspc \"get\"` before tuning.\n"
            "`ddspc \"get\"`: read status; omit the value.\n"
            "`ddspc \"freeze\"`: queue a freeze of the active DDSPC run; omit the value. "
            "Learning, regularization changes, and exploration stop while control continues. "
            "Requires an active DDSPC profile; repeating a pending or completed freeze is harmless.\n"
            "`ddspc \"set-history\" [30,3]`: stage [history,future] frame counts. "
            "Supported pairs are [20,2], [30,3], [40,3], and [50,3]; both values must be integers "
            "and the servo must be off.\n"
            "`ddspc \"set-integral-gain\" 0.2` stages the per-frame integral feedback gain "
            "for the next DDSPC run. Supply a finite, nonnegative number.\n"
            "`ddspc \"set-reg-start\" 1000`: stage the starting regularization; "
            "must be finite and at least the configured reg_cutoff.\n"
            "`ddspc \"set-reg-cutoff\" 0.01`: stage the regularization floor; "
            "must be finite, positive, and no greater than the configured reg_start.\n"
            "`ddspc \"set-reg-divisor\" 4`: stage the divisor used to reduce regularization "
            "toward the cutoff; must be finite and greater than 1.\n"
            "`ddspc \"set-reg-interval\" 200`: stage the regularization reduction interval "
            "in valid frames; must be an integer from 1 to 2147483647.\n"
            "`ddspc \"set-n-exploration\" 2500`: stage the exploration duration in valid frames; "
            "must be an integer from 0 to 2147483647. Zero disables exploration.\n"
            "`ddspc \"set-exploration-sigma\" 0.01`: stage the standard deviation of the "
            "exploration noise in command waves, before clipping; must be finite and nonnegative.\n"
            "`ddspc \"set-gamma\" 1.0`: stage the RLS forgetting factor; "
            "must be finite and in (0, 1].\n"
            "`ddspc \"set-continue-learning\" false`: stage whether learning continues after "
            "exploration; requires a JSON boolean, true or false. False freezes the run after "
            "exploration, immediately on entry if n_exploration is zero."),
        commander::arg("value",
            "Supply the number, boolean, or [history,future] array required by the action. "
            "Omit it for get and freeze (JSON null is also accepted).\n"
            "Setters update the in-memory configured profile for the next DDSPC entry; "
            "they do not change the active run or save the startup TOML. "
            "Use `ddspc \"get\"` for current values because startup configuration can override defaults.\n"
            "To apply tuning, enter each command separately in the Heimdallr text client:\n"
            "1. `servo \"off\"` to leave the current servo mode.\n"
            "2. `ddspc \"get\"`, then the required set-* commands above "
            "(for example, `ddspc \"set-history\" [30,3]`). Check each response's configured profile.\n"
            "3. `servo \"ddspc\"` to start a fresh DDSPC run and enable nested offload.\n"
            "4. `ddspc \"get\"` to check that active matches the intended configured profile "
            "once the fringe tracker processes the transition. Repeating `servo \"ddspc\"` "
            "while already selected does not apply staged changes.\n"
            "Every successful action returns configured (the staged profile), active (the current "
            "run's profile), and runtime (freeze_pending, frozen, and freeze_reason). "
            "Active and runtime are null when no DDSPC profile is active, including before "
            "the fringe tracker processes entry. The active profile is not proof of valid fringe tracking.\n"
            "Freeze is asynchronous: poll `ddspc \"get\"` until runtime.frozen is true "
            "and runtime.freeze_pending is false. Freeze reasons are manual or after_exploration; "
            "freeze_reason is null before freezing. There is no unfreeze action; leave DDSPC "
            "and re-enter to start a fresh run.\n"
            "On an error, correct the action, value, or required servo state and check status "
            "before continuing. If entry or freeze stays pending, check the fringe-tracker service. "
            "To stop DDSPC, use `servo \"off\"`; to stop offload too, use `offload \"off\"`.",
            nlohmann::json(nullptr)));
    m.def("offload", set_offload_mode, "Set the offload (slow servo) mode",
        commander::arg("mode", "One of 'off', 'nested', 'gd', 'mod', or 'manual'.", "off"));
    // Settings routines...
    m.def("offload_time", set_offload_time, "Set the offload time in ms",
        commander::arg("time", "Offload interval in milliseconds, from 10 to 10000.", 1000));
    m.def("set_search_offset", set_search_offset, "Set the search offset in microns. \n This is added to the search position when starting a search.", 
        commander::arg("offset", "Per-beam search offsets in micrometres; omitted beams are set to zero.", std::vector<double>(N_TEL, 0.0)));
    m.def("dl", set_delay_line, "Set a delay line value in microns", 
        commander::arg("beam", "Beam number from 1 to 4."),
        commander::arg("value", "Absolute delay-line position in micrometres.", 0.0));
    m.def("dls", set_delay_lines_wrapper, "Set a delay line value in microns", 
        commander::arg("dl1", "Beam 1 delay-line position in micrometres."),
        commander::arg("dl2", "Beam 2 delay-line position in micrometres."),
        commander::arg("dl3", "Beam 3 delay-line position in micrometres."),
        commander::arg("dl4", "Beam 4 delay-line position in micrometres."));
    m.def("gain", set_gain, "Set the gain for the servo loop",
        commander::arg("gain", "Phase-delay proportional gain.", 0.0));
    m.def("fixed_dl", set_fixed_dl, "Set the fixed delay line value",
        commander::arg("value", "Fixed delay line: 0 for none, or 1 to 4.", 0));
    m.def("ggain", set_ggain, "Set the gain for the GD servo loop",
        commander::arg("gain", "Group-delay gain before boxcar normalization.", 0.0));
    m.def("offload_gd_gain", set_offload_gd_gain, "Set the gain when operating GD only in steps",
        commander::arg("gain", "Gain used by group-delay-only offloading.", 0.0));
    m.def("dl_type", set_delay_line_type, "Set the delay line type and initialize.",
        commander::arg("type", "Delay-line implementation: 'piezo', 'hfo', 'rmn', or 'off'.", "piezo"));
    m.def("set_gd_threshold", set_gd_threshold, "Set GD SNR threshold",
        commander::arg("value", "Group-delay SNR threshold.", 5.0));
    m.def("set_pd_threshold", set_pd_threshold, "Set PD SNR threshold",
        commander::arg("value", "Phase-delay SNR threshold.", 4.5));
    m.def("set_gd_search_reset", set_gd_search_reset, "Set GD search reset threshold",
        commander::arg("value", "Group-delay SNR threshold that resets fringe search.", 5.0));
    m.def("set_dit", set_dit, "Set the DIT in seconds",
        commander::arg("dit", "Detector integration time in seconds, no greater than 0.05.", 0.001));
    m.def("set_bad_pixels", set_bad_pixels, "Set the bad pixel map from 4 vectors", 
        commander::arg("k1x", "X pixel coordinates to mask in the K1 image.", std::vector<int>()),
        commander::arg("k1y", "Y pixel coordinates to mask in the K1 image.", std::vector<int>()),
        commander::arg("k2x", "X pixel coordinates to mask in the K2 image.", std::vector<int>()),
        commander::arg("k2y", "Y pixel coordinates to mask in the K2 image.", std::vector<int>()));
    m.def("set_gd_boxcar", set_gd_boxcar, "Set the number of frames for the GD boxcar average",
        commander::arg("n", "Number of frames in the group-delay average, from 1 to 1000.", 32));
    m.def("tweak_gd_offsets", tweak_gd_offsets, "Add offsets to beams 1,2,4 and project to baseline space", 
        commander::arg("offset1", "Phase offset added to beam 1 in radians.", 0.0),
        commander::arg("offset2", "Phase offset added to beam 2 in radians.", 0.0),
        commander::arg("offset4", "Phase offset added to beam 4 in radians.", 0.0));
    m.def("set_gd_offsets", set_gd_offsets, "Set the GD offsets directly from a list of offsets for beams 1,2,4", 
        commander::arg("offset1", "Absolute phase offset for beam 1 in radians.", 0.0),
        commander::arg("offset2", "Absolute phase offset for beam 2 in radians.", 0.0),
        commander::arg("offset4", "Absolute phase offset for beam 4 in radians.", 0.0));
    m.def("beams_active", beams_active, "Set which beams are active",
        commander::arg("b1", "Beam 1 state: 1 for active, 0 for inactive.", 1),
        commander::arg("b2", "Beam 2 state: 1 for active, 0 for inactive.", 1),
        commander::arg("b3", "Beam 3 state: 1 for active, 0 for inactive.", 1),
        commander::arg("b4", "Beam 4 state: 1 for active, 0 for inactive.", 1));
    m.def("dlr", delay_line_relative_move, "Move the delay lines by a relative amount", 
        commander::arg("dl_move1", "Relative beam 1 delay-line move in micrometres.", 0.0),
        commander::arg("dl_move2", "Relative beam 2 delay-line move in micrometres.", 0.0),
        commander::arg("dl_move3", "Relative beam 3 delay-line move in micrometres.", 0.0),
        commander::arg("dl_move4", "Relative beam 4 delay-line move in micrometres.", 0.0));
    m.def("search", set_search_params, "Set the fringe tracker search parameter", 
        commander::arg("delta", "Search step in micrometres, greater than 0 and at most 10.", 0.5),
        commander::arg("turnaround", "Number of steps before reversing direction, from 1 to 1000.", 10));
    // Special wag routines, and status.
    m.def("set_itime", set_itime, "Set the target integration time",
        commander::arg("itime", "Target integration time in seconds, from 0 to 1000.", 100));
    m.def("status", get_status, "Get the status of the system");
    m.def("ft_telemetry", get_ft_telemetry,
          "Get buffered fringe-tracker performance samples",
          commander::arg("stream_id", "Stream ID returned by the first request.",
                         std::uint64_t(0)),
          commander::arg("after_seq", "Last sequence written by the client.",
                         std::uint32_t(0)),
          commander::arg("limit", "Maximum samples to return; zero queries the cursor.",
                         std::uint32_t(0)));
    m.def("settings", get_settings, "Get current system settings");
    m.def("test", test, "Make a test pattern - fractional DM motion every n samples.",
        commander::arg("beam", "Beam number from 1 to 4."),
        commander::arg("value", "Fractional DM piston applied by the test pattern.", 0.0),
        commander::arg("n", "Number of samples between test-pattern changes.", 10));
    m.def("zero_gd_offsets", zero_gd_offsets, "Zero the group delay offsets i.e. track on this position");
    m.def("foreground", set_foreground, "Set (1) or unset (0) foreground delay line offsets",
        commander::arg("state", "1 applies foreground offsets; 0 removes them.", 1));
    m.def("expstatus", expstatus, "Get the exposure time status (success if complete)");
    m.def("default_gains", default_gains, "Set the gains to default values");
    m.def("get_baseline_im", get_baseline_image, "Get a baseline image for K1 or K2 as an encoded string",
        commander::arg("filter", "Spectral filter, either 'K1' or 'K2'."),
        commander::arg("baseline", "Zero-based baseline index from 0 to 5."));
}

int quit(int error) {
    // This is called when the server is asked to quit. We want to clean up the threads and the DMs neatly.
    info("Shutting down Heimdallr...");
    // Later, we should put more of the end of main material here.
    // Unacquire the lock neatly, ready for a new server.
	unacquire_single_instance_lock();
    exit(error);
}

int main(int argc, char* argv[]) {
    IMAGE K1, K2;

    // Read in the configuration file
    if (argc < 2) {
         info("Usage: %s <config file>.toml [options]", argv[0]);
        return 1;
    } else {
        config = toml::parse_file(argv[1]);
         info("Configuration file read: %s", log_stringify(config["name"]).c_str());
    }

    // The loglevel is the first thing to set up!
    settings.s.loglevel=3; // Default to INFO
    if (config.contains("loglevel")) {
        settings.s.loglevel = config["loglevel"].value_or(3);
        set_log_level(settings.s.loglevel);
        info("Log level set to %d", settings.s.loglevel);
    }

    try {
        settings.ddspc_configured = heimdallr_ddspc::read_config(config);
    } catch (const std::exception& e) {
        error("Invalid DDSPC configuration: %s", e.what());
        return 1;
    }

    try {
        ddspc_snapshot_writer = std::make_unique<heimdallr_ddspc::SnapshotWriter>(
            heimdallr_ddspc::default_snapshot_root(),
            [](bool success, const std::string& message) {
                if (success) info("DDSPC snapshot saved: %s", message.c_str());
                else error("DDSPC snapshot failed: %s", message.c_str());
            });
    } catch (const std::exception& e) {
        error("Could not start DDSPC snapshot writer: %s", e.what());
        return 1;
    }

    // Exit immediately if another instance of this server is running.
#ifdef SIMULATE
    const char *lock_path = "/tmp/asg.heimdallr.sim.lock";
#else
    const char *lock_path = "/tmp/asg.heimdallr.lock";
#endif
    if (!acquire_single_instance_lock(lock_path))
        return 1;
    

    // Fill in default settings (ideally from config file!)
    // Thresholds for fringe tracking (now variables)
    settings.s.gd_threshold = 8.0;
    settings.s.pd_threshold = 4.5;
    settings.s.gd_search_reset = 6.0;
    settings.s.kp = 0.05;
    settings.s.gd_gain = settings.s.kp / INIT_N_GD_BOXCAR;
    settings.s.offload_gd_gain = 0.1;
    settings.s.servo_mode=SERVO_OFF;
    settings.s.offload_mode=OFFLOAD_OFF;
    settings.s.delay_line_type="off";
    settings.s.offload_time_ms=20;
    settings.s.fixed_dl=3;
    settings.s.search_offset = {0.0, 0.0, 0.0, 0.0};
    settings.s.target_itime=0.0;

#ifndef SIMULATE
    // Initialise the DMs
    for (int i = 0; i < N_TEL; i++) {
        if (ImageStreamIO_openIm(&DMs[i], ("dm" + std::to_string(i+1) + "disp04").c_str()) != IMAGESTREAMIO_SUCCESS) {
            error("Failed to open DM image stream for dm%d", i+1);
            quit(1);
        }
        if (ImageStreamIO_openIm(&master_DMs[i], ("dm" + std::to_string(i+1)).c_str()) != IMAGESTREAMIO_SUCCESS) {
            error("Failed to open master DM image stream for dm%d", i+1);
            quit(1);
        }
    }

    // Initialise the camera SHM feeds.
    if (ImageStreamIO_openIm(&K1, "hei_k1") != IMAGESTREAMIO_SUCCESS) {
        error("Failed to open K1 image stream");
        quit(1);
    }
    if (ImageStreamIO_openIm(&K2, "hei_k2") != IMAGESTREAMIO_SUCCESS) {
        error("Failed to open K2 image stream");
        quit(1);
    }
#else
    if (ImageStreamIO_openIm(&K1, "hei_k1") != IMAGESTREAMIO_SUCCESS) {
        error("Failed to open simulated K1 image stream");
        quit(1);
    }
    if (ImageStreamIO_openIm(&K2, "hei_k2") != IMAGESTREAMIO_SUCCESS) {
        error("Failed to open simulated K2 image stream");
        quit(1);
    }
    info("Simulation mode!");
   
#endif
    K1ft = new ForwardFt(&K1);
    K2ft = new ForwardFt(&K2);

    // Start the FFT threads
    K1ft->start();
    K2ft->start();

    // Start the main fringe-tracking thread. 
    std::thread fringe_thread(fringe_tracker);
    
    // Prepare the thread parameters.
    struct sched_param param;
    int policy;
    param.sched_priority=SCHED_PRIORITY;
    
    // Set the K1ft, K2ft and fringe-tracking threads to real-time priority.
    pthread_setschedparam(K1ft->thread.native_handle(), SCHED_FIFO, &param);
    pthread_setschedparam(K2ft->thread.native_handle(), SCHED_FIFO, &param);
    pthread_setschedparam(fringe_thread.native_handle(), SCHED_FIFO, &param);
    pthread_getschedparam(fringe_thread.native_handle(), &policy, &param);
     info("Fringe thread priority: %d  Priority policy: %d\n", param.sched_priority, policy); 

    // Set a delay line, and start the offloading thread.
    initialize_delay_line(config["servo"]["dl_type"].value_or("rmn"));
    std::thread offloading_thread(dl_offload);

    // Start camera status polling in a dedicated client thread.
#ifndef SIMULATE
    start_camera_client();
#endif

    // Initialize the commander server and run it
    commander::Server s(argc, argv);
    s.run();

#ifndef SIMULATE
    stop_camera_client();
#endif
    
    keep_offloading=false;
    sem_post(&sem_offload);
    offloading_thread.join();

    // Join the fringe-tracking thread
    {
        std::lock_guard<std::mutex> lock(settings.mutex);
        settings.s.servo_mode = SERVO_STOP;
    }
    fringe_thread.join();
    ddspc_snapshot_writer->stop();
    ddspc_snapshot_writer.reset();

    // Join the FFTW threads. 
    K1ft->stop();
    K2ft->stop();

    return quit(0);
}
