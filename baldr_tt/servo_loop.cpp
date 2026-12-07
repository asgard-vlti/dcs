#include "baldr_tt.h"
//#define PRINT_TIMING
//#define PRINT_TIMING_ALL
//#define DEBUG
//#define DEBUG_FILTER6
#define DARK_OFFSET 1000
#define DM_MAX_R 5.0
#define N_TT_BOXCAR 840 // A very composite number
#define MAX_TILT 0.8

long unsigned int cnt=0, cnt_since_init=0;
long unsigned int nerrors=0;
int *im_boxcar[N_BOXCAR];
// Boxcar average of the tip/tilt response to
// the focus modulation. 
double ttx_boxcar[N_TT_BOXCAR], tty_boxcar[N_TT_BOXCAR];
int tt_boxcar_ix=0;
double *window, *subim;
double *im_av, *im_plus, *im_minus;
// Norm_imsub will be a width * width vector (width found out later)
Eigen::Matrix<double, Eigen::Dynamic, 1> norm_imsub;
float *im_plus_sum, *im_minus_sum;
std::mutex im_mutex; 
TTMet_save ttmet_save;   

void set_dm_tilt_foc(double tx_in, double ty_in, double focus){
#ifdef SIMULATE
    return;
#endif
    double r2=0.0;
    // Rotate the input tip/tilt by the current rotation matrix. 
    // This allows us to correct for any rotation between the DM and the image.
    double tx = control_u.R(0,0)*tx_in + control_u.R(0,1)*ty_in;
    double ty = control_u.R(1,0)*tx_in + control_u.R(1,1)*ty_in;

    // Set DM tip/tilt and focus terms.
    for (int j=0; j<12; j++)
        for (int i=0; i<12; i++)
        {
            r2 = (i-5.5)*(i-5.5)+(j-5.5)*(j-5.5);
            if (r2 > DM_MAX_R*DM_MAX_R) r2 = DM_MAX_R*DM_MAX_R;
            DM_low.array.D[12*j+i] = ty * (i - 5.5) / DM_MAX_R + 
                tx * (5.5 - j) / DM_MAX_R + focus * (1.0 - 2*r2/DM_MAX_R/DM_MAX_R);
        }
    ImageStreamIO_sempost(&master_DM, 1);
}

// Initialise variables and arrays on startup
void initialise_servo(){
    cnt_since_init = 0;
    // Check the subarray.
    if (subarray.md->naxis != 2) {
        throw std::runtime_error("Subarray is not 2D");
    }
    if (subarray.md->size[1] != sz) {
        throw std::runtime_error("Subarray is not square");
    }
    // Now we know the image size, allocate memory!
    im_av = (double*) malloc(sizeof(double) * sz * sz);
    im_plus = (double*) malloc(sizeof(double) * width * width);
    im_minus = (double*) malloc(sizeof(double) * width * width);
    im_plus_sum = (float*) malloc(sizeof(float) * width * width);
    im_minus_sum = (float*) malloc(sizeof(float) * width * width);
    window = (double*) malloc(sizeof(double) * width * width);
    subim = (double*) malloc(sizeof(double) * width * width);
    // Initialise the size of the norm_imsub vector to be width * width.
    norm_imsub.resize(width * width);
     // Initialise the window to a super-Gaussian with a 1/e^2 width equal to the image size.
    int ssz = (int)width;
    for (int ii=0; ii<ssz; ii++) {
        for (int jj=0; jj<ssz; jj++) {
            double temp = ((double)(ii - ssz / 2) * (double)(ii - ssz / 2) +
            (double)(jj - ssz / 2) * (double)(jj - ssz / 2)) /
            (double)(ssz / 2) / (double)(ssz / 2);
            window[ii*width + jj] = std::exp(-temp*temp);
        }
    }

    // Set these images to zero.
    for (int j=0;j<sz*sz;j++) im_av[j]=0;
    for (int j=0;j<width*width;j++){
        im_plus[j]=0;
        im_minus[j]=0;
        subim[j]=0;
        im_plus_sum[j]=0;
        im_minus_sum[j]=0;
        norm_imsub(j)=0;
    } 

    // Set the tt boxcar averages to zero.
    rt_status.s.ttx_avg=0;
    rt_status.s.tty_avg=0;
    for (int j=0;j<N_TT_BOXCAR;j++){
        ttx_boxcar[j]=0;
        tty_boxcar[j]=0;
    }

    // Allocate memory for the boxcar averages and set to zero.
    for (int i=0;i<N_BOXCAR;i++){
        im_boxcar[i] = (int*) malloc(sizeof(int) * sz * sz);
        for (int j=0;j<sz*sz;j++){
            im_boxcar[i][j]=0;
        }
    }

    // Initialise the control_u and control_a structures to zero.
    control_u.tx = 0.0;
    control_u.ty = 0.0;
    control_u.ho_ix = 0;
    control_u.ho_sign = 1;
    control_u.DM.setZero();
}

//------------------------------------------------------------------------------
// Drain any outstanding semaphore posts so that
// the next semwait() really waits for a fresh frame.
//------------------------------------------------------------------------------
static inline void catch_up_with_sem(IMAGE* img, int semid) {
    // keep grabbing until there are no more pending posts
    while (ImageStreamIO_semtrywait(img, semid) == 0) { /* nothing just do it*/; }
}

// The main AO servo loop
void servo_loop(){
    double add_tx, add_ty;
    timespec now;
#ifdef DEBUG_ALL
    timespec now_all, then_all;
#endif
    initialise_servo();
    cnt = subarray.md->cnt0;
    catch_up_with_sem(&subarray, 2);
    bool previous_frame_modulated = false;
    bool plus_valid = false, minus_valid = false;
    while (true) {
        {
            std::lock_guard<std::mutex> dm_lock(dm_command_mutex);
            if (settings.s.servo_mode == SERVO_STOP) break;
        }
        cnt_since_init++; //This should "never" wrap around, as a long int is big.
        // See if there was a semaphore signalled for the next frame to be ready in K1 and K2
        ImageStreamIO_semwait(&subarray, 2);
        // If we are here, then a new frame is available in both K1 and K2. 
        // Check that there has not been a counting error.
        if(subarray.md->cnt0 == cnt){
            info("FT: Semaphore signalled but no new frame");
            nerrors++;
            continue;
        }
        
        // Check for missed frames
        if (subarray.md->cnt0 > cnt+2){
            info("Missed frames! Image: %llu Servo: %lu", (unsigned long long)subarray.md->cnt0, cnt);
            // Catch up!
            catch_up_with_sem(&subarray, 2);
            cnt = subarray.md->cnt0 - 1;
            nerrors++;
        }
        cnt++;

        // In NDMR mode, the first pixel of the image contains the frame counter. 
        // Data are not valid unless this is less than:
        // control_u.nbreads - 1 - control_u.tsig_len
        if ( (control_u.nbreads > 1) && (subarray.array.SI32[0] > (int)(control_u.nbreads - 1 - control_u.tsig_len)) ) {
                continue;
        }
#ifdef PRINT_TIMING
        timespec then;
        clock_gettime(CLOCK_REALTIME, &then);
#endif
        // Copy the data from the IMAGE subarray to the subimage.
        for (int ii=0; ii<width; ii++) {
            for (int jj=0; jj<width; jj++) {
                int y = settings.s.py - width/2 + ii;
                int x = settings.s.px - width/2 + jj;
                subim[ii*width + jj] = (double)(subarray.array.SI32[y*sz + x]-DARK_OFFSET);
            }
        }
        // Compute the weighted flux within +/- width/2 of the current (px, py) position.
        rt_status.mutex.lock();
        rt_status.s.flux=0;
        rt_status.s.tx = 0;
        rt_status.s.ty = 0;
        for (int ii=0; ii<width; ii++) {
            for (int jj=0; jj<width; jj++) {
                double y = ii - width/2;
                double x = jj - width/2;
                rt_status.s.flux += window[ii*width + jj] * subim[ii*width + jj];
                rt_status.s.tx += window[ii*width + jj] * subim[ii*width + jj] * x;
                rt_status.s.ty += window[ii*width + jj] * subim[ii*width + jj] * y;
            }
        }
        rt_status.s.tx /= rt_status.s.flux;
        rt_status.s.ty /= rt_status.s.flux;
        // If the flux is above the threshold, compute the new DM settings and update the DM image. 
        // Otherwise, skip the DM update and just wait for the next frame.
        if (rt_status.s.flux > settings.s.flux_threshold) {
            // Compute the new DM settings. For now, just a simple proportional controller on the tip/tilt, 
            // and a focus term that is proportional to the flux (this is just to test that the focus term is working).
            add_tx = settings.s.ttg * rt_status.s.tx / PIX_PER_TT;
            add_ty = settings.s.ttg * rt_status.s.ty / PIX_PER_TT;
            // Threshold add_tx and add_ty to MAX_TILT/2
            if (add_tx > MAX_TILT/2) {
                add_tx = MAX_TILT/2;
            } else if (add_tx < -MAX_TILT/2) {
                add_tx = -MAX_TILT/2;
            }
            if (add_ty > MAX_TILT/2) {
                add_ty = MAX_TILT/2;
            } else if (add_ty < -MAX_TILT/2) {
                add_ty = -MAX_TILT/2;
            }
        } else {
            add_tx = 0.0;
            add_ty = 0.0;
        }
        rt_status.mutex.unlock();
        std::unique_lock<std::mutex> dm_lock(dm_command_mutex);
        control_u.tx = (1-settings.s.ttl) * (control_u.tx - settings.s.ttxo) + add_tx;
        control_u.ty = (1-settings.s.ttl) * (control_u.ty - settings.s.ttyo) + add_ty;

        // Threshold the tip/tilt to be within the maximum allowed range of +/- MAX_TILT.
        if (control_u.tx > MAX_TILT) {
            control_u.tx = MAX_TILT;
        } else if (control_u.tx < -MAX_TILT) {
            control_u.tx = -MAX_TILT;
        }
        if (control_u.ty > MAX_TILT) {
            control_u.ty = MAX_TILT;
        } else if (control_u.ty < -MAX_TILT) {
            control_u.ty = -MAX_TILT;
        }

        // Based on where we are in the modulation, set the high-order modes to be 
        // either positive or negative - relevant for the next image.
        control_u.ho_ix = (control_u.ho_ix + 1) % HO_CYCLE;
        int last_ho_sign = control_u.ho_sign;
        if (control_u.ho_ix == HO_CYCLE - 1) {
            control_u.ho_sign *= -1;
        }

        // Set the DM if we are in the appropriate mode. Add in the coupling terms to the tip/tilt.
        if ((settings.s.servo_mode == SERVO_HO) || (settings.s.servo_mode == SERVO_TT))
            set_dm_tilt_foc(control_u.tx + settings.s.ttx_coupling * settings.s.focus_amp * control_u.ho_sign / PIX_PER_TT,
                control_u.ty + settings.s.tty_coupling * settings.s.focus_amp * control_u.ho_sign / PIX_PER_TT,
                settings.s.focus_offset + settings.s.focus_amp * control_u.ho_sign);
        else if (update_DM_when_off) {
            set_dm_tilt_foc(settings.s.ttxo, settings.s.ttyo, settings.s.focus_offset);
            update_DM_when_off = false;
        }

        MetSample sample{};
        sample.tx = rt_status.s.tx;
        sample.ty = rt_status.s.ty;
        sample.mx = control_u.tx;
        sample.my = control_u.ty;
        sample.servo_mode = settings.s.servo_mode;
        sample.estimate.fill(std::numeric_limits<double>::quiet_NaN());
        std::copy_n(control_a.last_command.data(), N_MODES, sample.command.begin());
        const bool modulating = sample.servo_mode != SERVO_OFF && settings.s.focus_amp != 0;
        if (!modulating) plus_valid = minus_valid = false;
        if (control_u.ho_ix > 0) {
            bool& phase_valid = last_ho_sign > 0 ? plus_valid : minus_valid;
            if (control_u.ho_ix == 1) phase_valid = true;
            phase_valid = phase_valid && previous_frame_modulated && modulating;
        }
        previous_frame_modulated = modulating;
        dm_lock.unlock();

        // Accumulate the im_plus and im_minus images for the high-order modulation.
        // ho_ix=0 : last frame invalid.
        // ho_ix=1 : last frame valid
        // ho_ix=2 : last frame valid 
        // ...
        // ho_ix = (HO_CYCLE-1) : last frame valid. Just sent changed focus.

        im_mutex.lock();
        if (control_u.ho_ix > 0) {
            // Remove the part of the boxcar average that is being replaced.
            rt_status.s.ttx_avg -= ttx_boxcar[tt_boxcar_ix];
            rt_status.s.tty_avg -= tty_boxcar[tt_boxcar_ix];
            if (last_ho_sign > 0) {
                // Clear the plus image at the start of the plus phase.
                if (control_u.ho_ix==1) for (int j=0;j<width*width;j++) im_plus[j]=0; 
                for (int j=0;j<width*width;j++) {
                    im_plus[j] += subim[j];
                }
                // Save if at the end of cycle
                if (control_u.ho_ix == (HO_CYCLE-1)) {
                    for (int j=0;j<width*width;j++) im_plus_sum[j] += im_plus[j];
                }
                // Save the tip/tilt boxcar average for the current ho_ix.
                ttx_boxcar[tt_boxcar_ix] = rt_status.s.tx/N_TT_BOXCAR;
                tty_boxcar[tt_boxcar_ix] = rt_status.s.ty/N_TT_BOXCAR;
            } else {
                // Clear the minus image at the start of the minus phase.
                if (control_u.ho_ix==1) for (int j=0;j<width*width;j++) im_minus[j]=0; 
                for (int j=0;j<width*width;j++) {
                    im_minus[j] += subim[j];
                }
                // Save if at the end of cycle
                if (control_u.ho_ix == (HO_CYCLE-1)) {
                    for (int j=0;j<width*width;j++) im_minus_sum[j] += im_minus[j];
                }
                // Save the tip/tilt boxcar average for the current ho_ix.
                ttx_boxcar[tt_boxcar_ix] = -rt_status.s.tx/N_TT_BOXCAR;
                tty_boxcar[tt_boxcar_ix] = -rt_status.s.ty/N_TT_BOXCAR;
            }
            // Update the boxcar average of the tip/tilt response to the focus modulation.
            rt_status.s.ttx_avg += ttx_boxcar[tt_boxcar_ix];
            rt_status.s.tty_avg += tty_boxcar[tt_boxcar_ix];
            tt_boxcar_ix = (tt_boxcar_ix + 1) % N_TT_BOXCAR;
        } 
        im_mutex.unlock();

        // Are we ready for the high order loop? If so, subtract
        // the inverted im_minus from im_plus.
        if (control_u.ho_ix == (HO_CYCLE-1)){
            im_mutex.lock();
            double sum_both=0;
            for (int j=0;j<width*width;j++) sum_both += im_plus[j] + im_minus[j];
            for (int j=0;j<width*width;j++) {
                norm_imsub(j) = (im_plus[j] - im_minus[width*width - 1 - j]) / sum_both;
            }
            im_mutex.unlock();
            // Here we compute the high-order modes based on norm_imsub, again with
            // a leaky integrator.
            {
                std::lock_guard<std::mutex> dm_lock(dm_command_mutex);
                sample.servo_mode = settings.s.servo_mode;
                if (sample.servo_mode != SERVO_OFF && (recon_loaded || sample.servo_mode == SERVO_HO)) {
                    const Eigen::Matrix<double, N_MODES, 1> estimate = control_u.recon * norm_imsub;
                    sample.valid = recon_loaded && plus_valid && minus_valid && estimate.allFinite();
                    if (sample.valid)
                        std::copy_n(estimate.data(), N_MODES, sample.estimate.begin());
                    if (sample.servo_mode == SERVO_HO)
                        control_a.mode_amplitudes = (1-settings.s.hol) * control_a.mode_amplitudes - settings.s.hog * estimate;
                }

                if (settings.s.servo_mode != SERVO_OFF){
                    // Matrix multiply the high-order modes by the amplitudes to get the DM shape.
                    control_u.DM = control_a.modes * control_a.mode_amplitudes;
                    // Update the DM image with the new high-order shape.
                    for (int i=0; i<N_ACTUATORS; i++)
                        DM_high.array.D[i] = control_u.DM(i);
                    ImageStreamIO_sempost(&master_DM, 1);
                    control_a.last_command = control_a.mode_amplitudes;
                }
                std::copy_n(control_a.last_command.data(), N_MODES, sample.command.begin());
            }
        }
        {
            std::lock_guard<std::mutex> lock(ttmet_save.mutex);
            ttmet_save.samples[ttmet_save.cnt] = sample;
            ttmet_save.cnt = (ttmet_save.cnt + 1) % N_TTMET;
        }

        // Done with critical parts. Update the boxcar average
        // !!! This doesn't work in NDMR mode, as we skip some cnt
        int ix = cnt % N_BOXCAR;
        for (int i=0;i<sz*sz;i++) {
            im_av[i] -= (double)im_boxcar[ix][i];
            im_boxcar[ix][i] = subarray.array.SI32[i] - DARK_OFFSET;
            im_av[i] += im_boxcar[ix][i];
        }
    }
}
