import sys
import subprocess
import numpy as np
import threading
import time
import datetime
from PyQt5 import QtWidgets, QtCore
import pyqtgraph as pg

# --- CONFIGURACIÓN ---
NFFT = 8192
SAMPLE_RATE = 8e6  # 8 MHz
RUTA_EJECUTABLE_C = "./spectrum" 

class HiloDeDatos(QtCore.QThread):
    nueva_data_signal = QtCore.pyqtSignal(np.ndarray)

    def __init__(self, proceso_c):
        super().__init__()
        self.proceso_c = proceso_c
        self.corriendo = True
        self.bytes_por_bloque = NFFT * 8 

    def run(self):
        while self.corriendo:
            try:
                datos_acumulados = b''
                while len(datos_acumulados) < self.bytes_por_bloque:
                    bytes_faltantes = self.bytes_por_bloque - len(datos_acumulados)
                    chunk = self.proceso_c.stdout.read(bytes_faltantes)
                    if not chunk: 
                        break 
                    datos_acumulados += chunk
                
                if len(datos_acumulados) != self.bytes_por_bloque:
                    print("El proceso en C se cerró o se detuvo.")
                    break
                
                data_np = np.frombuffer(datos_acumulados, dtype=np.float64)
                self.nueva_data_signal.emit(data_np)
                
            except Exception as e:
                print(f"Error crítico leyendo datos: {e}")
                break

    def detener(self):
        self.corriendo = False
        self.wait()

class VentanaPrincipal(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Mini-GQRX HackRF (8 MHz - 5 FPS)")
        self.resize(1000, 600)

        self.freq_central_actual = 100e6 
        
        self.grabando = False
        self.segundos_a_grabar = 0
        self.contador_fps = 0
        self.archivo_csv = None

        self.proceso_c = subprocess.Popen(
            [RUTA_EJECUTABLE_C],
            stdin=subprocess.PIPE,  
            stdout=subprocess.PIPE, 
            stderr=sys.stderr,      
            bufsize=0               
        )

        widget_central = QtWidgets.QWidget()
        self.setCentralWidget(widget_central)
        layout_principal = QtWidgets.QVBoxLayout(widget_central)

        # Gráfica
        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setBackground('k') 
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self.plot_widget.setLabel('left', 'Potencia (dB)')
        self.plot_widget.setLabel('bottom', 'Frecuencia (MHz)')
        self.plot_widget.setYRange(-90, -10) 
        self.curva_espectro = self.plot_widget.plot(pen=pg.mkPen('g', width=1.5)) 
        layout_principal.addWidget(self.plot_widget)

        # Panel Controles
        panel_controles = QtWidgets.QHBoxLayout()
        
        # 1. Frecuencia
        self.input_freq = QtWidgets.QLineEdit("100.0")
        btn_set_freq = QtWidgets.QPushButton("Set Freq (MHz)")
        btn_set_freq.clicked.connect(self.enviar_frecuencia)
        panel_controles.addWidget(QtWidgets.QLabel("Freq Centro:"))
        panel_controles.addWidget(self.input_freq)
        panel_controles.addWidget(btn_set_freq)
        
        # 2. LNA
        self.input_lna = QtWidgets.QLineEdit("16")
        self.input_lna.setFixedWidth(40) 
        btn_set_lna = QtWidgets.QPushButton("Set LNA")
        btn_set_lna.clicked.connect(self.enviar_lna)
        panel_controles.addWidget(QtWidgets.QLabel(" LNA:"))
        panel_controles.addWidget(self.input_lna)
        panel_controles.addWidget(btn_set_lna)

        # 3. Panel de Audio DSP 
        panel_audio = QtWidgets.QHBoxLayout()
        
        self.input_audio = QtWidgets.QLineEdit("100.0")
        self.input_audio.setFixedWidth(60)
        btn_set_audio = QtWidgets.QPushButton("Sintonizar")
        btn_set_audio.clicked.connect(self.enviar_freq_audio)
        
        self.combo_modo = QtWidgets.QComboBox()
        self.combo_modo.addItems(["FM", "AM"])
        self.combo_modo.currentIndexChanged.connect(self.enviar_modo)
        
        self.btn_play = QtWidgets.QPushButton("▶ Escuchar")
        self.btn_play.setStyleSheet("background-color: darkgreen; color: white; font-weight: bold;")
        self.btn_play.setCheckable(True)
        self.btn_play.toggled.connect(self.toggle_audio)

        panel_audio.addWidget(QtWidgets.QLabel(" Freq Audio (MHz):"))
        panel_audio.addWidget(self.input_audio)
        panel_audio.addWidget(btn_set_audio)
        panel_audio.addWidget(QtWidgets.QLabel(" Modo:"))
        panel_audio.addWidget(self.combo_modo)
        panel_audio.addWidget(self.btn_play)
        
        layout_principal.addLayout(panel_audio) 

        # 4. Control de Grabación CSV
        self.input_grabacion = QtWidgets.QLineEdit("5")
        self.input_grabacion.setFixedWidth(40)
        self.btn_grabar = QtWidgets.QPushButton("Grabar Datos")
        self.btn_grabar.setStyleSheet("background-color: darkred; color: white; font-weight: bold;")
        self.btn_grabar.clicked.connect(self.iniciar_grabacion)
        panel_controles.addWidget(QtWidgets.QLabel(" Segs:"))
        panel_controles.addWidget(self.input_grabacion)
        panel_controles.addWidget(self.btn_grabar)

        layout_principal.addLayout(panel_controles)

        self.frecuencias = np.fft.fftshift(np.fft.fftfreq(NFFT, 1/SAMPLE_RATE))
        self.actualizar_rango_x()
        
        self.hilo_datos = HiloDeDatos(self.proceso_c)
        self.hilo_datos.nueva_data_signal.connect(self.actualizar_grafica)
        self.hilo_datos.start()

    def actualizar_grafica(self, data_db):
        data_ordenada = np.fft.fftshift(data_db)
        eje_x_mhz = (self.frecuencias + self.freq_central_actual) / 1e6
        self.curva_espectro.setData(eje_x_mhz, data_ordenada)

        if self.grabando:
            if self.contador_fps % 5 == 0:
                hora_actual = datetime.datetime.now().strftime('%H:%M:%S')
                data_str = ",".join([f"{val:.2f}" for val in data_ordenada])
                self.archivo_csv.write(f"{hora_actual},{data_str}\n")
                
                self.segundos_a_grabar -= 1
                print(f"Guardado... Faltan {self.segundos_a_grabar} segundos.")

                if self.segundos_a_grabar <= 0:
                    self.grabando = False
                    self.archivo_csv.close()
                    self.btn_grabar.setText("Grabar Datos")
                    self.btn_grabar.setStyleSheet("background-color: darkred; color: white; font-weight: bold;")
                    self.btn_grabar.setEnabled(True)
                    print("¡Grabación finalizada con éxito!")

            self.contador_fps += 1

    def iniciar_grabacion(self):
        if self.grabando: 
            return 
        try:
            segs = int(self.input_grabacion.text())
            if segs > 0:
                self.segundos_a_grabar = segs
                self.contador_fps = 0
                self.grabando = True
                
                nombre_archivo = f"espectro_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                self.archivo_csv = open(nombre_archivo, 'w')
                
                eje_x_mhz = (self.frecuencias + self.freq_central_actual) / 1e6
                cabecera_freq = ",".join([f"{f:.4f}" for f in eje_x_mhz])
                self.archivo_csv.write(f"Hora_Captura,{cabecera_freq}\n")
                
                print(f"Iniciando grabación en: {nombre_archivo}")
                self.btn_grabar.setText("Grabando...")
                self.btn_grabar.setStyleSheet("background-color: gray; color: white; font-weight: bold;")
                self.btn_grabar.setEnabled(False)
            else:
                print("El tiempo debe ser mayor a 0.")
        except ValueError:
            print("Tiempo inválido. Usa números enteros.")

    def enviar_comando(self, tipo, valor):
        comando = f"{tipo} {int(valor)}\n"
        try:
            self.proceso_c.stdin.write(comando.encode())
            self.proceso_c.stdin.flush()
        except Exception as e:
            print(f"Error enviando comando: {e}")

    def enviar_frecuencia(self):
        try:
            freq_mhz = float(self.input_freq.text())
            self.freq_central_actual = freq_mhz * 1e6
            self.enviar_comando('F', self.freq_central_actual)
            self.actualizar_rango_x()
        except ValueError:
            print("Frecuencia inválida")

    def enviar_lna(self):
        try:
            lna_val = int(self.input_lna.text())
            if 0 <= lna_val <= 40:
                self.enviar_comando('L', lna_val)
                print(f"LNA ajustado a: {lna_val}")
            else:
                print("Error: El LNA debe estar entre 0 y 40")
        except ValueError:
            print("Valor LNA inválido. Usa números enteros.")

    def actualizar_rango_x(self):
        self.plot_widget.setXRange(
            (self.freq_central_actual - SAMPLE_RATE/2)/1e6,
            (self.freq_central_actual + SAMPLE_RATE/2)/1e6
        )

    def closeEvent(self, event):
        self.hilo_datos.detener()
        self.proceso_c.terminate()
        if self.grabando and self.archivo_csv:
            self.archivo_csv.close()
        event.accept()

    def enviar_freq_audio(self):
        try:
            freq_mhz = float(self.input_audio.text())
            freq_hz = int(freq_mhz * 1e6)
            self.enviar_comando('A', freq_hz)
            print(f"Sintonizador DSP fijado en: {freq_mhz} MHz")
        except ValueError:
            print("Frecuencia de audio inválida")

    def enviar_modo(self):
        modo_idx = self.combo_modo.currentIndex()
        self.enviar_comando('M', modo_idx)

    def toggle_audio(self, checked):
        if checked:
            self.enviar_freq_audio() 
            self.enviar_comando('P', 1)
            self.btn_play.setText("■ Silenciar")
            self.btn_play.setStyleSheet("background-color: darkred; color: white; font-weight: bold;")
        else:
            self.enviar_comando('P', 0)
            self.btn_play.setText("▶ Escuchar")
            self.btn_play.setStyleSheet("background-color: darkgreen; color: white; font-weight: bold;")

if __name__ == '__main__':
    app = QtWidgets.QApplication(sys.argv)
    ventana = VentanaPrincipal()
    ventana.show()
    sys.exit(app.exec_())