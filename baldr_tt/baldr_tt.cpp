#define TOML_IMPLEMENTATION
#include "baldr_tt.h"
#include <math.h>
#include <unistd.h>
#include <pthread.h>
#include <string>
#include <algorithm>
#define SCHED_PRIORITY 70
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
int beam=1, width=21, sz=0;
bool update_DM_when_off=true;
std::string recon_dir = "";
PIDSettings settings;
RTStatus rt_status;
ControlU control_u;
bool recon_loaded = false;
static ModeFile mode_file;
ControlA control_a;
IMAGE DM_low;
IMAGE DM_high;
IMAGE master_DM;
IMAGE subarray;
std::mutex dm_command_mutex;

// Utility functions

// Based on https://sourceforge.net/p/libb64/git/ci/master/tree/examples/c-example1.c
// If bandwith is an issue, we could compress the data before encoding it.
std::string encode(const char* input, unsigned int size)
{
	/* set up a destination buffer large enough to hold the encoded data */
    // print the size of the input
    //std::cout << "Size of input: " << size << std::endl;
	//char* output = (char*)malloc(size*4/3 + 4); /* large enough */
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

// Read the fits file containing the modes and store it in the provided Eigen matrix. 
// The file should have N_MODES rows and N_ACTUATORS columns, but can have 
// fewer than N_MODES rows, in which case the remaining modes will be set to zero.
bool read_modes(std::string filename, Eigen::Matrix<double, N_ACTUATORS, N_MODES> &modes)
{
    fitsfile *fptr;   /* pointer to the FITS file, defined in fitsio.h */
    int status = 0;   /* CFITSIO status value MUST be initialized to zero! */
    int nfound;
    long naxes[2] = {1,1};
    double *data;

    std::ifstream input(filename, std::ios::binary);
    std::string bytes{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    void *buffer = bytes.data();
    size_t size = bytes.size();
    if (bytes.empty() || fits_open_memfile(&fptr, filename.c_str(), READONLY,
                                          &buffer, &size, 0, nullptr, &status)) {
        error("Error opening file: %s", filename.c_str());
        return false;
    }
    if (fits_read_keys_lng(fptr, "NAXIS", 1, 2, naxes, &nfound, &status)) {
        error("Error reading NAXIS from file: %s", filename.c_str());
        return false;
    }
    if ((naxes[0] != N_ACTUATORS) || (naxes[1] > N_MODES)) {
        error("Error: modes file has wrong dimensions. Expected %dx%d, got %ldx%ld", N_ACTUATORS, N_MODES, naxes[0], naxes[1]);
        return false;
    }
    const long nread = naxes[0] * naxes[1];
    data = new double[nread];
    if (fits_read_img(fptr, TDOUBLE, 1, nread, NULL, data, NULL, &status)) {
        error("Error reading image data from file: %s", filename.c_str());
        delete[] data;
        return false;
    }
    // Fill missing modes with zero and copy present FITS rows.
    modes.setZero();
    for (long i = 0; i < naxes[1]; i++) {
        for (long j = 0; j < naxes[0]; j++) {
            modes((int)j, (int)i) = data[i*naxes[0] + j];
        }
    }
    delete[] data;
    fits_close_file(fptr, &status);
    mode_file.fits_base64 = encode(bytes.data(), bytes.size());
    mode_file.server_id = std::to_string(getpid()) + "-" +
        std::to_string(std::chrono::system_clock::now().time_since_epoch().count());
    return true;
}

//----------commander functions from here---------------

bool load_reconstructor(std::string filename){
    // Load in the reconstructor to a Eigen matrix from a fitx file.
   info("Loading reconstructor from file: %s/%s", recon_dir.c_str(), filename.c_str());

    // Read the reconstructor from the fits file. The first step is 
    // to read the dimensions of the reconstructor from the fits file.
    fitsfile *fptr;   /* pointer to the FITS file, defined in fitsio.h */
    int status = 0;   /* CFITSIO status value MUST be initialized to zero! */
    int nfound;
    long naxes[2] = {1,1};
    if (fits_open_file(&fptr, (recon_dir + "/" + filename).c_str(), READONLY, &status)) {
        error("Error opening file: %s/%s", recon_dir.c_str(), filename.c_str());
        return false;
    }
    if (fits_read_keys_lng(fptr, "NAXIS", 1, 2, naxes, &nfound, &status)) {
        error("Error reading NAXIS from file: %s/%s", recon_dir.c_str(), filename.c_str());
        return false;
    }
    // The N_MODES is the fast axis.
    if ((naxes[0] != N_MODES) || (naxes[1] != width*width)) {
        error("Error: reconstructor file has wrong dimensions. Expected %dx%d, got %ldx%ld", N_MODES, width*width, naxes[0], naxes[1]);
        return false;
    }
    const long nread = naxes[0] * naxes[1];
    double *data = new double[nread];
    if (fits_read_img(fptr, TDOUBLE, 1, nread, NULL, data, NULL, &status)) {
        error("Error reading image data from file: %s/%s", recon_dir.c_str(), filename.c_str());
        delete[] data;
        return false;
    }
    // Fill the reconstructor matrix with the data from the fits file.
    decltype(control_u.recon) recon(N_MODES, width*width);
    for (long i = 0; i < naxes[1]; i++) {
        for (long j = 0; j < naxes[0]; j++) {
            recon((int)j, (int)i) = data[i*naxes[0] + j];
        }
    }
    delete[] data;
    fits_close_file(fptr, &status);
    std::lock_guard<std::mutex> lock(dm_command_mutex);
    control_u.recon.swap(recon);
    recon_loaded = true;
    return true;
}

// Set the servo mode
void set_servo_mode(std::string mode) {
    int new_mode;
    if (mode == "off") {
        new_mode = SERVO_OFF;
    } else if (mode == "tt") {
        new_mode = SERVO_TT;
    } else if (mode == "ho") {
        new_mode = SERVO_HO;
    } else {
        info("Servo mode not recognised");
        return;
    }
    std::lock_guard<std::mutex> dm_lock(dm_command_mutex);
    std::lock_guard<std::mutex> settings_lock(settings.mutex);
    settings.s.servo_mode = new_mode;
    if (new_mode == SERVO_OFF) update_DM_when_off = true;
    // Reset the control_u parameters !!! TODO
    info("Servo mode updated to %d", new_mode);
    return;
}


// Set the tt gain.
void set_ttg(double gain) {
    settings.mutex.lock();
    settings.s.ttg = gain;
    settings.mutex.unlock();
}

// Set the high order gain
void set_hog(double gain) {
    settings.mutex.lock();
    settings.s.hog = gain;
    settings.mutex.unlock();
}

// Set the high order leaky integrator term
void set_hol(double leak) {
    settings.mutex.lock();
    settings.s.hol = leak;
    settings.mutex.unlock();
}

// Set the tip/tilt leaky integrator term
void set_ttl(double leak) {
    settings.mutex.lock();
    settings.s.ttl = leak;
    settings.mutex.unlock();
}

// Set the amplitude of the focus term
void set_focus_amp(double focus) {
    settings.mutex.lock();
    settings.s.focus_amp = focus;
    settings.mutex.unlock();
}

// Setter functions for thresholds. 
void set_flux_threshold(double val) { 
    settings.mutex.lock();
    settings.s.flux_threshold = val; 
    settings.mutex.unlock();
}

void set_pxy(int px_new, int py_new){
    // Check that the new px and py are more than width/2 from the edge, 
    // otherwise we might have problems with the Gaussian window.
    if (px_new < width/2 || px_new > sz - width/2 || py_new < width/2 || py_new > sz - width/2) {
        info("px and py must be between %d and %d", width/2, sz - width/2);
        return;
    }
    // Set px and py!
    settings.mutex.lock();
    settings.s.px = px_new;
    settings.s.py = py_new;
    settings.mutex.unlock();
    // For debugging, print the new px and py.
    info("px and py updated to %d %d", px_new, py_new);
}

void set_tto(double x, double y){
    std::lock_guard<std::mutex> dm_lock(dm_command_mutex);
    settings.mutex.lock();
    settings.s.ttxo = x;
    settings.s.ttyo = y;
    settings.mutex.unlock();
    update_DM_when_off = true;
}

void set_focus_offset(double offset){
    std::lock_guard<std::mutex> dm_lock(dm_command_mutex);
    settings.mutex.lock();
    settings.s.focus_offset = offset;
    settings.mutex.unlock();
    update_DM_when_off = true;
}

bool stop_and_clear_dm(){
    std::lock_guard<std::mutex> dm_lock(dm_command_mutex);
    {
        std::lock_guard<std::mutex> settings_lock(settings.mutex);
        settings.s.servo_mode = SERVO_OFF;
        settings.s.ttxo = 0.0;
        settings.s.ttyo = 0.0;
        settings.s.focus_offset = 0.0;
    }
    update_DM_when_off = false;
    control_u.tx = 0.0;
    control_u.ty = 0.0;
    control_a.mode_amplitudes.setZero();
    control_a.last_command.setZero();
    control_u.DM.setZero();
#ifndef SIMULATE
    std::fill_n(DM_low.array.D, N_ACTUATORS, 0.0);
    std::fill_n(DM_high.array.D, N_ACTUATORS, 0.0);
    ImageStreamIO_sempost(&master_DM, 1);
#endif
    info("Stopped servo and cleared Baldr TT DM channels for beam %d", beam);
    return true;
}

void set_coupling(double ttx_coupling, double tty_coupling){
    settings.mutex.lock();
    settings.s.ttx_coupling = ttx_coupling;
    settings.s.tty_coupling = tty_coupling;
    settings.mutex.unlock();
}

void auto_coupling(double scale){
    // This function will set the tip/tilt coupling terms based on the observed tilt. 
    // The idea is that if we see a tilt in the image, we can estimate how much of that 
    // is due to the focus modulation, and set the coupling terms accordingly.
    rt_status.mutex.lock();
    double ttx_coupling = settings.s.ttx_coupling + scale * rt_status.s.ttx_avg / settings.s.focus_amp;
    double tty_coupling = settings.s.tty_coupling + scale * rt_status.s.tty_avg / settings.s.focus_amp;
    rt_status.mutex.unlock();
    set_coupling(ttx_coupling, tty_coupling);
}

Status get_status() {
    rt_status.mutex.lock();
    Status s = rt_status.s;
    rt_status.mutex.unlock();
    s.tx = std::round(s.tx*1000)/1000.0;
    s.ty = std::round(s.ty*1000)/1000.0;
    s.ttx_avg = std::round(s.ttx_avg*1000)/1000.0;
    s.tty_avg = std::round(s.tty_avg*1000)/1000.0;
    s.flux = std::round(s.flux*10)/10.0;
    s.cnt = cnt % 10000; 
    return s;
}

Settings get_settings() {
    settings.mutex.lock();
    Settings s=settings.s;
    settings.mutex.unlock();
    return s;
}

std::string set_bad_pixels(std::vector<int> x, std::vector<int> y) {
    // Set the bad pixels are valid
    // Set the bad pixels
    return "OK";
}

Peak peak(){
    Peak p;
    p.px_new = 0;
    p.py_new = 0;
    p.sz = sz;

    double max = 0.0;
    for (int i=0;i<sz;i++){
        for (int j=0;j<sz;j++){
            if (im_av[i*sz+j] > max){
                max = im_av[i*sz+j];
                p.px_new = j;
                p.py_new = i;
            }
        }
    }
    return p;
}

void zero_tt(){
    Peak p = peak();
    // Set the new px and py. Error checking is done in set_pxy.
    set_pxy(p.px_new, p.py_new);
    // Log the new px and py to /usr/local/etc/ttN.txt
    std::string tt_file = "/usr/local/etc/tt" + std::to_string(beam) + ".txt";
    std::ofstream ofs(tt_file, std::ofstream::trunc);
    if (ofs.is_open()) {
        ofs << p.px_new << " " << p.py_new << std::endl;
    } else {
        info("Warning: could not write to %s", tt_file.c_str());
    }
}

TTMet get_ttmet(unsigned int last_cnt){
    TTMet ttmet_vec;
    std::vector<MetSample> samples;
    samples.reserve(N_TTMET);
    {
        std::lock_guard<std::mutex> lock(ttmet_save.mutex);
        ttmet_vec.cnt = ttmet_save.cnt;
        for (unsigned int ix = last_cnt % N_TTMET; ix != ttmet_vec.cnt; ix = (ix + 1) % N_TTMET)
            samples.push_back(ttmet_save.samples[ix]);
    }
    ttmet_vec.server_id = mode_file.server_id;
    for (const auto& s : samples) {
        ttmet_vec.tx.push_back(std::round(s.tx * 1000) / 1000);
        ttmet_vec.ty.push_back(std::round(s.ty * 1000) / 1000);
        ttmet_vec.mx.push_back(std::round(s.mx * 1000) / 1000);
        ttmet_vec.my.push_back(std::round(s.my * 1000) / 1000);
        ttmet_vec.servo_mode.push_back(s.servo_mode);
        ttmet_vec.ho_est_valid.push_back(s.valid);
        ttmet_vec.ho_est.emplace_back(s.estimate.begin(), s.estimate.end());
        ttmet_vec.ho_cmd.emplace_back(s.command.begin(), s.command.end());
    }
    return ttmet_vec;
}

ImAvgs poke_mode(int mode_ix, double amplitude){
	ImAvgs im_avgs;
	im_avgs.width=0;
	im_avgs.im_plus_sum_encoded = "";
	im_avgs.im_minus_sum_encoded = "";
    if (mode_ix < 0 || mode_ix >= N_MODES) {
        info("Invalid mode index. Must be between 0 and %d", N_MODES - 1);
        return im_avgs;
    }
    // Encode the current im_plus_sum and im_minus_sum as base64 strings.
    im_mutex.lock();
    im_avgs.im_plus_sum_encoded = encode((char*)im_plus_sum, sizeof(float)*width*width);
    im_avgs.im_minus_sum_encoded = encode((char*)im_minus_sum, sizeof(float)*width*width);
    im_mutex.unlock();
    
    im_avgs.width = width;

    // Set the control_u DM command to be the poke of the given mode and amplitude.
    {
        std::lock_guard<std::mutex> dm_lock(dm_command_mutex);
        control_a.mode_amplitudes.setZero();
        control_a.mode_amplitudes(mode_ix) = amplitude;
    }
    info("Poking mode %d with amplitude %f", mode_ix, amplitude);

    // Wait 10ms for DM to settle, then set the im_plus_sum 
    // and im_minus_sum to zero.
    usleep(10000);
    im_mutex.lock();
    for (int j=0;j<width*width;j++){
        im_plus_sum[j]=0;
        im_minus_sum[j]=0;
    }
    im_mutex.unlock();

    return im_avgs;
}

COMMANDER_REGISTER(m)
{
    using namespace commander::literals;
    // You can register a function or any other callable object as
    // long as the signature is deductible from the type.
    m.def("servo", set_servo_mode, "Set the servo mode", "mode"_arg="off");
    m.def("status", get_status, "Get the status of the system");
    m.def("settings", get_settings, "Get current system settings");
    m.def("ttg", set_ttg, "Set the tip/tilt gain for the servo loop", "gain"_arg=0.0);
    m.def("ttl", set_ttl, "Set the tip/tilt leak term", "gain"_arg=0.01);
    m.def("hog", set_hog, "Set the high-order gain for the servo loop", "gain"_arg=0.0);
    m.def("hol", set_hol, "Set the high-order leak term", "gain"_arg=0.01);
    m.def("focamp", set_focus_amp, "Set the amplitude of the focus term", "focus"_arg=0.0);
    m.def("focoff", set_focus_offset, "Set the focus offset", "offset"_arg=0.0);
    m.def("pxy", set_pxy, "Set the origin pixels for tip/tilt", "px"_arg=15, "py"_arg=15);
    m.def("tto", set_tto, "Set tip/tilt offsets", "tx"_arg=0, "ty"_arg=0);
    m.def("flux_threshold", set_flux_threshold, "Set flux threshold", "value"_arg=100.0);
    m.def("peak", peak, "Find the current peak pixel in the average image");
    m.def("zero_tt", zero_tt, "Zero tip/tilt based on current image position");
    m.def("mode_file", []() { return mode_file; }, "Get the loaded mode-definition FITS bytes");
    m.def("ttmet", get_ttmet, "Get the saved tip/tilt metrology", "last_cnt"_arg=0);
    m.def("poke", poke_mode, "Poke the DM with a given mode and amplitude", "mode_ix"_arg=0, "amplitude"_arg=0.1);
    m.def("stop_clear_dm", stop_and_clear_dm, "Stop the TT servo and clear its two DM channels");
    m.def("recon", load_reconstructor, "Load a reconstructor from a fits file", "filename"_arg="recon.fits");
    m.def("set_coupling", set_coupling, "Set the tip/tilt coupling terms", "ttx_coupling"_arg=0.0, "tty_coupling"_arg=0.0);
    m.def("auto_coupling", auto_coupling, "Set the tip/tilt coupling terms based on observed tilt", "scale"_arg=1.0);
    m.def("badpix", set_bad_pixels, "Set the bad pixels", "x"_arg=std::vector<int>(), "y"_arg=std::vector<int>());
 }

int main(int argc, char* argv[]) {
    // Read in the configuration file
    if (argc < 2) {
        info("Usage: %s <config file>.toml [options]", argv[0]);
        return 1;
    } else {
        config = toml::parse_file(argv[1]);
        info("Configuration file read: %s", config["name"].value_or("unknown"));
    }
    beam = config["beam"].value_or(1);
    width = config["width"].value_or(21);
    
#ifndef SIMULATE
    // Initialise the DM
    ImageStreamIO_openIm(&DM_low, ("dm" + std::to_string(beam) + "disp01").c_str()); 
    ImageStreamIO_openIm(&DM_high, ("dm" + std::to_string(beam) + "disp02").c_str()); 
    ImageStreamIO_openIm(&master_DM, ("dm" + std::to_string(beam)).c_str());

    // Initialise the two forward Fourier transform objects
    ImageStreamIO_openIm(&subarray, ("baldr" + std::to_string(beam)).c_str());
#else
    ImageStreamIO_openIm(&subarray, "sbaldr1");
    info("Simulation mode!");
#endif
	sz =  subarray.md->size[0];

    // Set the reconstructor directory baed on beam number, if not given.
    recon_dir = config["recon_dir"].value_or("/data/custom/fdpr/beam" + std::to_string(beam));
   
    // Attempt to load the reconstructor from the recon_dir. Set to 
    // all zeros if it fails.
    std::string recon_file = config["recon_file"].value_or("recon.fits");
    if (!load_reconstructor(recon_file)) {
        info("Failed to load reconstructor. Setting to all zeros.");
        control_u.recon.setZero(N_MODES, width*width);
    }
    // Exit immediately if another instance of this server is running.
    char lockfile[256];
    sprintf(lockfile, "/tmp/asg.baldr_tt.%d.lock", beam);
    if (!acquire_single_instance_lock(lockfile)) {
        info("Another instance of this server is already running for beam %d. Exiting.", beam);
        return 1;
    }

    settings.s.px = config["px"].value_or(15);
    settings.s.py = config["py"].value_or(15);
    // If /usr/local/etc/ttN.txt exists, override px and py with its values.
    {
        std::string tt_file = "/usr/local/etc/tt" + std::to_string(beam) + ".txt";
        std::ifstream ifs(tt_file);
        if (ifs.is_open()) {
            int px_file, py_file;
            if (ifs >> px_file >> py_file) {
                info("Loaded px=%d py=%d from %s", px_file, py_file, tt_file.c_str());
                set_pxy(px_file, py_file);
            }
        }
    }
    settings.s.ttyo=0;
    settings.s.ttxo=0;
    settings.s.gauss_hwidth = config["gauss_hwidth"].value_or(3.0);
    settings.s.ttg = config["ttg"].value_or(0.01);
    settings.s.ttl = config["ttl"].value_or(0.01);
    settings.s.hog = config["hog"].value_or(0.2); 
    settings.s.hol = config["hol"].value_or(0.01);
    settings.s.focus_amp = config["focus_amp"].value_or(0.02);
    settings.s.focus_offset = config["focus_offset"].value_or(0.0);
    settings.s.flux_threshold = config["flux_threshold"].value_or(10000.0);
    settings.s.servo_mode = SERVO_OFF;
    // Read in the influence functions from the "modefile" fits file.
    std::string modefile = config["modefile"].value_or("modes.fits");
    if (!read_modes(modefile, control_a.modes)) {
        error("Error reading modes file. Exiting.");
        return 1;
    }

    // Compute the rotation matrix R based on the rotation angle in the config file. 
    double angle = config["dm_rotation"][beam-1].value_or(0.0);
    double cos_angle = std::cos(angle * M_PI / 180.0);
    double sin_angle = std::sin(angle * M_PI / 180.0);
    control_u.R << cos_angle, -sin_angle, sin_angle, cos_angle;
    info("R matrix: %f %f %f %f", control_u.R(0,0), control_u.R(0,1), control_u.R(1,0), control_u.R(1,1));
    control_u.tsig_len = 1;
    control_u.nbreads = 1;

    // Start the camera client to keep dit, nbreads and tsig_len in sync.
    start_camera_client();

    // Start the main servo thread. 
    std::thread servo_thread(servo_loop);
    
    // Prepare the thread parameters.
    struct sched_param param;
    int policy;
    param.sched_priority=SCHED_PRIORITY;
    
    // Set the K1ft, K2ft and fringe-tracking threads to real-time priority.
    pthread_setschedparam(servo_thread.native_handle(), SCHED_FIFO, &param);
    pthread_getschedparam(servo_thread.native_handle(), &policy, &param);
    info("Servo thread priority: %d  Priority policy: %d\n", param.sched_priority, policy); 

     
    printf("about to run commander server\n");
    
    // Initialize the commander server and run it
    commander::Server s(argc, argv);
    s.run();

    printf("about to join servo thread\n");

    // join the servo thread
    {
        std::lock_guard<std::mutex> dm_lock(dm_command_mutex);
        settings.s.servo_mode = SERVO_STOP;
    }
    servo_thread.join();

    stop_camera_client();

    unacquire_single_instance_lock();
    return 0;
}
