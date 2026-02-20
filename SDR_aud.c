#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <math.h>
#include <string.h>
#include <pthread.h>
#include <sys/time.h>
#include <complex.h>  // Importante para la matemática de DSP
#include <stdint.h>
#include <signal.h>
#include <fftw3.h>
#include <libhackrf/hackrf.h>
#include <liquid/liquid.h>

#define NFFT 8192
#define SAMPLE_RATE 8000000 
#define FPS_LIMIT 5.0
#define AUDIO_RATE 48000.0f

hackrf_device* device = NULL;
fftw_complex *in_fft, *out_fft;
fftw_plan plan_fft;
double window[NFFT];
double psd_output[NFFT]; 
volatile int programa_corriendo = 1;

// --- VARIABLES DE AUDIO DSP ---
volatile long long freq_central = 100000000;
volatile long long freq_audio = 100000000;
volatile int audio_activo = 0;
volatile int modo_am = 0; 

nco_crcf oscilador;
msresamp_crcf resampler;
freqdem demod_fm;
ampmodem demod_am;
FILE* pipe_audio = NULL;

// --- BUFFERS GLOBALES PARA PROCESAMIENTO POR BLOQUES ---
#define MAX_MUESTRAS 262144
float complex buf_mix[MAX_MUESTRAS];
float complex buf_resampleado[MAX_MUESTRAS / 10];
int16_t buf_audio[MAX_MUESTRAS / 10];

void inicializar_ventana() {
    for (int i = 0; i < NFFT; i++) {
        double a0 = 0.35875, a1 = 0.48829, a2 = 0.14128, a3 = 0.01168;
        window[i] = a0 - a1 * cos(2 * M_PI * i / (NFFT - 1)) +
                    a2 * cos(4 * M_PI * i / (NFFT - 1)) -
                    a3 * cos(6 * M_PI * i / (NFFT - 1));
    }
}

void inicializar_dsp() {
    oscilador = nco_crcf_create(LIQUID_VCO);
    float ratio = AUDIO_RATE / (float)SAMPLE_RATE;
    resampler = msresamp_crcf_create(ratio, 60.0f);
    demod_fm = freqdem_create(0.5f); 
    demod_am = ampmodem_create(0.5f, 0, 0);
}

void sintonizar_audio() {
    double offset = (double)freq_audio - (double)freq_central;
    float w = 2.0 * M_PI * offset / (double)SAMPLE_RATE;
    nco_crcf_set_frequency(oscilador, w);
    fprintf(stderr, "[C] Audio sintonizado a %lld Hz (Offset: %.0f Hz)\n", freq_audio, offset);
}

void* escuchar_comandos(void* arg) {
    char buffer[100];
    while (programa_corriendo && fgets(buffer, sizeof(buffer), stdin)) {
        char tipo;
        long long valor;
        if (sscanf(buffer, "%c %lld", &tipo, &valor) == 2) {
            if (tipo == 'F' || tipo == 'f') {
                freq_central = valor;
                hackrf_set_freq(device, (uint64_t)valor);
                sintonizar_audio(); 
            }
            else if (tipo == 'L' || tipo == 'l') {
                hackrf_set_lna_gain(device, (uint32_t)valor);
            }
            else if (tipo == 'A') { 
                freq_audio = valor;
                sintonizar_audio();
            }
            else if (tipo == 'M') { 
                modo_am = (int)valor;
                fprintf(stderr, "[C] Modo cambiado a %s\n", modo_am ? "AM" : "FM");
            }
            else if (tipo == 'P') { 
                audio_activo = (int)valor;
                fprintf(stderr, "[C] Audio %s\n", audio_activo ? "REANUDADO" : "PAUSADO");
            }
        }
    }
    return NULL;
}

int rx_callback(hackrf_transfer* transfer) {
    int8_t* iq_data = (int8_t*) transfer->buffer;
    int num_muestras = transfer->valid_length / 2;
    int num_segmentos = num_muestras / NFFT;

    if (num_segmentos == 0) return 0;

    // --- MAGIA DSP (PROCESAMIENTO POR BLOQUES) ---
    if (audio_activo && pipe_audio) {
        if (num_muestras > MAX_MUESTRAS) num_muestras = MAX_MUESTRAS; 

        unsigned int num_salida = 0;
        
        for (int i = 0; i < num_muestras; i++) {
            buf_mix[i] = (iq_data[i*2] / 128.0f) + (iq_data[i*2+1] / 128.0f) * I;
        }
        
        nco_crcf_mix_block_down(oscilador, buf_mix, buf_mix, num_muestras);
        msresamp_crcf_execute(resampler, buf_mix, num_muestras, buf_resampleado, &num_salida);
        
        for (unsigned int j = 0; j < num_salida; j++) {
            float audio_out = 0.0f;
            if (modo_am) ampmodem_demodulate(demod_am, buf_resampleado[j], &audio_out);
            else freqdem_demodulate(demod_fm, buf_resampleado[j], &audio_out);
            
            buf_audio[j] = (int16_t)(audio_out * 8000.0f);
        }
        
        if (num_salida > 0) {
            fwrite(buf_audio, sizeof(int16_t), num_salida, pipe_audio);
        }
    }

    // --- GENERACIÓN DE LA GRÁFICA (FFT) ---
    double psd_temp[NFFT] = {0};
    for (int seg = 0; seg < num_segmentos; seg++) {
        for (int i = 0; i < NFFT; i++) {
            double real_part = (double)iq_data[(seg * NFFT + i) * 2] * window[i];
            double imag_part = (double)iq_data[(seg * NFFT + i) * 2 + 1] * window[i];
            in_fft[i] = real_part + imag_part * I; 
        }
        fftw_execute(plan_fft);
        for (int i = 0; i < NFFT; i++) {
            double re = creal(out_fft[i]);
            double im = cimag(out_fft[i]);
            psd_temp[i] += (re * re) + (im * im);
        }
    }

    struct timeval tv;
    gettimeofday(&tv, NULL);
    double tiempo_actual = tv.tv_sec + tv.tv_usec / 1000000.0;
    static double ultimo_envio = 0;

    if (tiempo_actual - ultimo_envio >= (1.0 / FPS_LIMIT)) {
        ultimo_envio = tiempo_actual;
        for (int i = 0; i < NFFT; i++) {
            double mag = psd_temp[i] / num_segmentos;
            psd_output[i] = 10.0 * log10(mag + 1e-20) - 60.0; 
        }
        fwrite(psd_output, sizeof(double), NFFT, stdout);
        fflush(stdout); 
    }
    return 0;
}

int main() {
    signal(SIGPIPE, SIG_IGN); 
    freopen(NULL, "wb", stdout); 

    // ABRIMOS APLAY UNA SOLA VEZ AL INICIO Y LO DEJAMOS EN ESPERA
    pipe_audio = popen("aplay -r 48000 -f S16_LE -t raw -c 1 -q 2>/dev/null", "w");

    in_fft = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * NFFT);
    out_fft = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * NFFT);
    plan_fft = fftw_plan_dft_1d(NFFT, in_fft, out_fft, FFTW_FORWARD, FFTW_ESTIMATE);
    
    inicializar_ventana();
    inicializar_dsp(); 

    hackrf_init();
    hackrf_open(&device);

    hackrf_set_freq(device, freq_central); 
    hackrf_set_sample_rate(device, SAMPLE_RATE); 
    hackrf_set_baseband_filter_bandwidth(device, 8000000); 
    hackrf_set_lna_gain(device, 16); 
    hackrf_set_vga_gain(device, 20);

    pthread_t tid_comandos;
    pthread_create(&tid_comandos, NULL, escuchar_comandos, NULL);

    hackrf_start_rx(device, rx_callback, NULL);
    while(programa_corriendo) sleep(1);

    hackrf_stop_rx(device);
    hackrf_close(device);
    hackrf_exit();
    
    // CERRAMOS APLAY AL SALIR
    if (pipe_audio) pclose(pipe_audio);
    
    fftw_destroy_plan(plan_fft);
    nco_crcf_destroy(oscilador);
    msresamp_crcf_destroy(resampler);
    freqdem_destroy(demod_fm);
    ampmodem_destroy(demod_am);
    
    return 0;
}