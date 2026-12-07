//
// /home/asg/.conda/envs/asgard/lib/python3.10/site-packages/asgard_lab_DM_tools/asgard_lab_MDM_controller.py 
// 
#include <complex> 
#include <fftw3.h>
#include <ImageStreamIO.h>
#include <stdlib.h>
#include <iostream>
#include <fstream>
#include <atomic>
#include <array>
#include <limits>
#define TOML_HEADER_ONLY 0
#include <toml.hpp>
#include <mutex>
#include <thread>
#include <Eigen/Dense>
#include <fmt/core.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <zmq.hpp>
#include <chrono>
#include <fitsio.h>
#include <semaphore.h>
#include <commander/commander.h>

//----------Defines-----------
//#define SIMULATE

#define N_MODES 11
#define N_ACTUATORS 144 // Including corners.
#define N_BOXCAR 16
#define N_TTMET 1000
#define HO_CYCLE 3 // A high-order cycle. 

#define FT_STARTING 0
#define FT_RUNNING 1
#define FT_STOPPING 2

#define SERVO_OFF 0
#define SERVO_TT 1
#define SERVO_HO 2
#define SERVO_STOP -1

// 0.4 on MDM = 30 pix on beams 1, 2, 3 and (roughly) 4.
// 0.2 gives a left to right amplitude of 0.7, while in my code, 1.0 would be +/- 1.0 (i.e. 2.0 total left to right) while 0.2 would be 0.4.
// i.e. the MDM has more tilt by a ratio 0.7/0.4 =1.75 
// MDM 0.4 = my tilt 0.4 * 1.75 = 0.7  = 30 pix.
// So the hardware gain should be 30/0.7 = 43
#define PIX_PER_TT 43.0 

//----- Structures and typedefs------
typedef std::complex<double> dcomp;

// Variables for actuation.
struct ControlU{
    double tx, ty;
    double dit;    // detector integration time in seconds
    int ho_sign;
    int ho_ix;
    int nbreads;
    int tsig_len;
    Eigen::Matrix<double, N_ACTUATORS, 1> DM;
    Eigen::Matrix<double, 2,2> R; //Rotation matrix.
    // We don't know the reconstructor size until we read it in from a file, 
    // so we will use a dynamic matrix for it.
    Eigen::Matrix<double, N_MODES, Eigen::Dynamic> recon;
};

// This is our knowledge of the DM modes
struct ControlA{
    Eigen::Matrix<double, N_MODES, 1> mode_amplitudes = Eigen::Matrix<double, N_MODES, 1>::Zero();
    Eigen::Matrix<double, N_MODES, 1> last_command = Eigen::Matrix<double, N_MODES, 1>::Constant(
        std::numeric_limits<double>::quiet_NaN());
    Eigen::Matrix<double, N_ACTUATORS, N_MODES> modes;
};

struct MetSample {
    double tx, ty, mx, my;
    int servo_mode;
    bool valid;
    std::array<double, N_MODES> estimate, command;
};

struct TTMet_save{
    std::mutex mutex;
    MetSample samples[N_TTMET];
    unsigned int cnt;
};

//-------Commander structs-------------
// An encoded 2D image in row-major form.
struct EncodedImage
{
    unsigned int szx, szy;
    std::string type;
    std::string message;
};

// The status, encoded as std::vector<double> for 
// key variables.
struct Status
{
    double flux, tx, ty, ttx_avg, tty_avg;
    int cnt;
};

// Settings struct for commander
struct Settings
{
    double ttg, ttl, hog, hol, focus_amp, flux_threshold;
    double gauss_hwidth;
    double ttxo, ttyo, focus_offset;
    double ttx_coupling, tty_coupling;
    int px, py;
    int servo_mode;
};

struct TTMet
{
    std::vector<double> tx, ty, mx, my;
    std::vector<int> servo_mode, ho_est_valid;
    std::vector<std::vector<double>> ho_est, ho_cmd;
    std::string server_id;
    unsigned int cnt;
};

struct ModeFile
{
    std::string server_id, fits_base64;
};

struct ImAvgs
{
    int width;
    std::string im_plus_sum_encoded;
    std::string im_minus_sum_encoded;
};

struct Peak
{
    int px_new;
    int py_new;
    int sz;
};

//-------End of Commander structs------

// Settings including a mutex.
struct PIDSettings{
    std::mutex mutex;
    Settings s;
};

// Status including a mutex.
struct RTStatus{
    std::mutex mutex;
    Status s;
};

// -------- Extern global definitions ------------
extern IMAGE DM_low;
extern IMAGE DM_high;
extern IMAGE master_DM;
extern IMAGE subarray;
// The statit initial input parameters
extern toml::table config;

// Parameters that really don't change after startup.
extern int beam, width, sz;
extern bool update_DM_when_off;

// Servo parameters. These are the parameters that will be adjusted by the commander
extern PIDSettings settings;
extern RTStatus rt_status;
extern ControlU control_u;
extern bool recon_loaded;
extern ControlA control_a;
extern long unsigned int cnt;

// Images - plus, minus and average
extern double *im_av, *im_plus, *im_minus;
extern float *im_plus_sum, *im_minus_sum;
extern std::mutex im_mutex;
extern std::mutex dm_command_mutex;
extern TTMet_save ttmet_save;

// Main thread function for fringe tracking.
void servo_loop();

extern std::mutex control_u_mutex;

Peak peak();
void start_camera_client();
void stop_camera_client();

