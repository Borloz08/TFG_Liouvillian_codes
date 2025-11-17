import numpy as np
import functools
import math
import matplotlib.pyplot as plt
import sys
from scipy.linalg import solve
import sympy as sp
from numba import jit, prange
import time 
import sys
from PyQt5.QtWidgets import (QMessageBox,
    QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, QWidget, QPushButton,
    QTabWidget, QListWidget, QCheckBox, QFileDialog, QLineEdit, QLabel, QDialog, QComboBox, QListWidgetItem, QMenu, QColorDialog, QSpinBox, QTableWidget, QTableWidgetItem, QGroupBox
)
from PyQt5.QtCore import Qt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
import csv

start_time = time.perf_counter()

np.set_printoptions(threshold=sys.maxsize) 

sigma_z = 1/2 * np.array([[1, 0], [0, -1]])
sigma_x = np.array([[0, 1], [1, 0]])

def build_hamiltonian(spins, couplings):
    """
    Builds the Hamiltonian for the system.

    spins: List of dictionaries with spin frequencies for each environment.
    couplings: Dictionary of couplings between environments.

    Returns:
        H: Hamiltonian matrix.
    """



    spin_keys = [key for key,_ in spins[0]]
    num_spins = sum(spin_keys)
    eye_list = [np.eye(2) for _ in range(num_spins)]

    total_hamiltonian = [np.zeros((2**num_spins, 2**num_spins), dtype=complex)for _ in range(len(spins))]


    spin_offset = 0
    for env in range(len(spins)):
        for num_spins_in_env, freq in spins[env]:
            for i in range(num_spins_in_env):
                temp_list = eye_list.copy()
                temp_list[spin_offset + i] = np.pi *2 * freq * sigma_z
                total_hamiltonian[env] += functools.reduce(np.kron, temp_list)
            spin_offset += num_spins_in_env
        spin_offset = 0

    for env in range(len(couplings)):
        for coupling, strength in couplings[env].items():
            i1, i2 = map(int, coupling.split("to"))
            idx_1 = min(i1,i2)
            idx_2 = max(i1,i2)
            if idx_1 != idx_2:
                for aa in range(list(spin_keys)[idx_1-1]):
                    for bb in range(list(spin_keys)[idx_2-1]):
                        temp_list = eye_list.copy()
                        idx_corr1 = sum(list(spin_keys)[:idx_1-1])+aa
                        idx_corr2 = sum(list(spin_keys)[:idx_2-1])+bb
                        temp_list[idx_corr1] = sigma_z
                        temp_list[idx_corr2] = sigma_z
                        total_hamiltonian[env] += strength * functools.reduce(np.kron, temp_list)

    return np.array(total_hamiltonian)

def build_liouvillian(hamiltonians, num_environments, exchange_rates=False):
    """
    Builds the Liouvillian for the system.

    hamiltonians: List of Hamiltonian matrices for each environment.
    gamma: Damping factor.
    exchange_rates: List of exchange rates between environments.
    num_environments: Number of environments.

    Returns:
        L: Liouvillian matrix.
    """
    sizeH = hamiltonians[0].shape[0]
    liouvillian = -1j * (np.kron(np.eye(sizeH), hamiltonians[0]) - np.kron(np.conjugate(hamiltonians[0]), np.eye(sizeH)))
    sizeL = liouvillian.shape[0]
    rows, cols = np.array(exchange_rates).shape
    square_matrix_exchange = np.tile(exchange_rates, (1, (rows // cols) + 1))[:, :rows]


    if num_environments > 1:
        # Validate exchange_rates dimensions
        if rows*cols != math.factorial(num_environments)/math.factorial(num_environments-2):
            raise ValueError("exchange_rates must be a matrix with dimensions: num_environments x (num_environments-1)")
        
        # Establecer la diagonal principal a 0
        np.fill_diagonal(square_matrix_exchange, 0)

        total_size = sizeL * num_environments
        liouvillian = np.zeros((total_size, total_size), dtype=complex)

        for i in range(num_environments):
            start_i, end_i = i * sizeL, (i + 1) * sizeL
            for j in range(num_environments):
                start_j, end_j = j * sizeL, (j + 1) * sizeL

                if i == j:
                    liouvillian[start_i:end_i, start_i:end_i] = (
                    -1j * (np.kron(np.eye(sizeH), hamiltonians[i]) - np.kron(np.conjugate(hamiltonians[i]), np.eye(sizeH))) - np.eye(sizeL) * sum(square_matrix_exchange[i])
                    )
                else:
                    liouvillian[start_i:end_i, start_j:end_j] = np.eye(sizeL) * square_matrix_exchange[i][j]

    # print(liouvillian)
    return liouvillian, square_matrix_exchange

def calculate_rhoextended(rho0, num_environments, square_exchange):
    """
    Calculates the extended rho0 matrix based on the exchange rates between environments.

    Args:
        rho0 (numpy.ndarray): Initial density matrix.
        num_environments (int): Number of environments.
        square_exchange (numpy.ndarray): Exchange rate matrix (NxN for N environments).

    Returns:
        numpy.ndarray: Extended rho0 matrix.
    """
    rho0 = rho0.reshape(-1, 1)

    # Check if multiple environments exist
    if num_environments > 1:
        # Construct the coefficients matrix and right-hand side vector using numpy operations
        coefficients = np.zeros((num_environments, num_environments))
        for i in range(num_environments - 1):
            coefficients[i, :] = square_exchange[:, i]
            coefficients[i, i] -= np.sum(square_exchange[i, :])
        coefficients[-1, :] = 1  # Normalization condition

        # Right-hand side vector
        b = np.zeros(num_environments)
        b[-1] = 1

        # Solve for populations
        populations = solve(coefficients, b)

        # Construct the extended rho0 matrix
        size = rho0.shape[0]
        rho0_extended = np.vstack([rho0 * pop for pop in populations])
    else:
        rho0_extended = rho0

    return rho0_extended
@jit(parallel=True, fastmath=True)
def matmul_optimized(exp_Dt, V, W):
    """
    Optimized matrix multiplication using Numba for parallelization.
    
    Args:
        exp_Dt: Array of shape (n, j, k), batch of matrices.
        V: Matrix of shape (i, j).
    
    Returns:
        Result of einsum equivalent, shape (n, i, l).
    """
    n, j, k = exp_Dt.shape
    i, l = V.shape
    # V_inv = np.linalg.inv(V)
    
    # Allocate result array
    result = np.zeros((n, i, l), dtype=np.complex128)
    
    for batch in prange(n):  # Parallelize over the batch dimension
        temp = np.dot(V, exp_Dt[batch])  # First matrix multiplication
        result[batch] = np.dot(temp, W)  # Second matrix multiplication
    
    return result

def calculate_signal(t_, liouvillian, rho0, rhoobs, num_environments, gamma=None):
    """
    Evolves the system and calculates the signal.

    t: Time vector.
    liouvillian: Liouvillian matrix.
    rho0: Initial density matrix.
    rhoobs: Observable matrix.
    gamma: Damping factor.
    num_environments: number of environments that exchange

    Returns:
        signal: Signal over time.
    """
    # if gamma is None:
    #     gamma = 0

    signal = [np.zeros(len(t_)) for _ in range(num_environments)]

    size = int(rho0.shape[0]/num_environments)

    eigenvalues, eigenvectorsR = np.linalg.eig(liouvillian)
    eigenvalues1, eigenvectorsL = np.linalg.eig(liouvillian.T.conj())
    V = eigenvectorsR
    W = eigenvectorsL.T.conj()

    exp_eigt = np.exp(np.einsum('n,j->nj',t_, eigenvalues))

    exp_Dt = np.array([np.diag(i) for i in exp_eigt])


    # print(time.perf_counter()-start_time)

    exp_Lt = matmul_optimized(exp_Dt,V,W)

    # print(time.perf_counter()-start_time)

    rhot = np.einsum('nij,jk->nik', exp_Lt, rho0)

    # damp = np.exp(-gamma*t_)


    for env in range(num_environments):

        rhot_env = rhot[:,env*size:(env+1)*size,:].reshape(len(t_), int(size**(1/2)),int(size**(1/2)))
        obs_env = np.einsum('ij,njk->nik', rhoobs.T,rhot_env)
        expected_obs = np.einsum('...ii->...', obs_env) #Trace
        signal[env] = np.real(expected_obs)

    complete_signal = np.sum(signal, axis=0)

    return complete_signal

def operator_lindbladian(operator):
    op_dagger = np.conjugate(operator.T)
    opdagatop = np.einsum('ij,jk->ik', op_dagger,operator)
    lindbladian = np.kron(np.conjugate(operator),operator)-0.5*(np.kron(np.eye(operator.shape[0]),opdagatop)+np.kron(np.conjugate(opdagatop),np.eye(operator.shape[0])))
    return lindbladian

def build_liouvillian_with_damping(spins, hamiltonians, num_spins, num_environments, exchange_rates=False, damp = None):
    """
    Builds the Liouvillian for the system.

    hamiltonians: List of Hamiltonian matrices for each environment.
    gamma: Damping factor.
    exchange_rates: List of exchange rates between environments.
    num_environments: Number of environments.

    Returns:
        L: Liouvillian matrix.
    """
    sizeH = hamiltonians[0].shape[0]
    liouvillian = -1j * (np.kron(np.eye(sizeH), hamiltonians[0]) - np.kron(np.conjugate(hamiltonians[0]), np.eye(sizeH)))
    sizeL = liouvillian.shape[0]
    rows, cols = np.array(exchange_rates).shape
    square_matrix_exchange = np.tile(exchange_rates, (1, (rows // cols) + 1))[:, :rows]

    eye_list = [np.eye(2) for _ in range(num_spins)]

    spin_damps = [[np.zeros((2**num_spins, 2**num_spins), dtype=complex)for _ in range(num_spins)] for _ in range(len(spins))]

    # print(np.array(spin_damps).shape)

    spin_offset = 0
    for env in range(len(spins)):
        for spin in range(num_spins):
            for num_spins_in_env, freq in spins[env]:
                for i in range(num_spins_in_env):
                    temp_list = eye_list.copy()
                    temp_list[spin_offset + i] = sigma_z
                    spin_damps[env][spin] += functools.reduce(np.kron, temp_list)
                spin_offset += num_spins_in_env
            spin_offset = 0

    # print(spin_damps[0][1])

    # total_Damping = np.sum(np.array([damp*operator_lindbladian(spin_damps[env][i] for i in range(num_spins))]),axis=1)


    if num_environments == 1:

        total_Damping = []
        for p in range(num_spins):
            total_Damping.append(damp*operator_lindbladian(spin_damps[0][p]))
        total_Damping = np.sum(np.array(total_Damping),axis=0)
        # print(total_Damping.shape)

        # total_Damping = np.sum(np.array([damp*operator_lindbladian(spin_damps[0][i] for i in range(num_spins))]),axis=1)


        liouvillian += total_Damping
        


    if num_environments > 1:
        # Validate exchange_rates dimensions
        if rows*cols != math.factorial(num_environments)/math.factorial(num_environments-2):
            raise ValueError("exchange_rates must be a matrix with dimensions: num_environments x (num_environments-1)")
        
        # Establecer la diagonal principal a 0
        np.fill_diagonal(square_matrix_exchange, 0)

        total_size = sizeL * num_environments
        liouvillian = np.zeros((total_size, total_size), dtype=complex)

        for i in range(num_environments):
            start_i, end_i = i * sizeL, (i + 1) * sizeL
            for j in range(num_environments):
                start_j, end_j = j * sizeL, (j + 1) * sizeL

                if i == j:
                    liouvillian[start_i:end_i, start_i:end_i] = (
                    -1j * (np.kron(np.eye(sizeH), hamiltonians[i]) - np.kron(np.conjugate(hamiltonians[i]), np.eye(sizeH))) - np.eye(sizeL) * sum(square_matrix_exchange[i])
                    )

                    total_Damping = []
                    for p in range(num_spins):
                        total_Damping.append(damp*operator_lindbladian(spin_damps[i][p]))
                    total_Damping = np.sum(np.array(total_Damping),axis=0)


                    liouvillian[start_i:end_i, start_i:end_i] += total_Damping
                else:
                    liouvillian[start_i:end_i, start_j:end_j] = np.eye(sizeL) * square_matrix_exchange[i][j]
        
    # print(liouvillian)
    
    # print(scipy.linalg.det(liouvillian))

    return liouvillian, square_matrix_exchange

def FTsignal(t, spins, couplings=None, exchange_rates=None, gamma=None, rho0=None, rhoobs=None):
    """
    Generalized function to calculate the Fourier Transform of the signal.

    t: Time vector.
    spins: List of dictionaries describing spin environments.
    couplings: Dictionary of coupling values between environments.
    exchange_rates: List of exchange rates between environments.
    gamma: Damping factor.
    rho0: Initial density matrix.
    rhoobs: Observable matrix.

    Returns:
        freq: Frequency vector.
        fft_magnitude: Magnitude of the Fourier Transform.
    """
    if couplings is None:
        couplings = {}

    if exchange_rates is None:
        exchange_rates = [[0]]

    if gamma is None:
        gamma = 0
    
    if rho0 is None:
        spin_keys = [key for key,_ in spins[0]]
        num_spins = sum(spin_keys)
        eye_list = [np.eye(2) for _ in range(num_spins)]

        rho0 = np.zeros((2**num_spins, 2**num_spins), dtype=complex)

        spin_offset = 0
        for num_spins_in_env, freq in spins[0]:
            for i in range(num_spins_in_env):
                temp_list = eye_list.copy()
                temp_list[spin_offset + i] = sigma_x
                rho0 += functools.reduce(np.kron, temp_list)
            spin_offset += num_spins_in_env

    if rhoobs is None:
        rhoobs = rho0

    num_environments = len(spins)


    hamiltonian = build_hamiltonian(spins,couplings)

    liouvillian, square_exchange = build_liouvillian_with_damping(spins,hamiltonian,num_spins,num_environments,exchange_rates=exchange_rates,damp=gamma)

    rho0_extended = calculate_rhoextended(rho0, num_environments, square_exchange)

    signal = calculate_signal(t, liouvillian, rho0_extended, rhoobs, num_environments, gamma=gamma)

    # Fourier Transform
    dt = t[1] - t[0]
    freq = np.fft.fftfreq(len(signal), d=dt)
    fft_signal = np.fft.fft(signal)
    fft_magnitude = np.abs(fft_signal)

    return freq[:len(freq) // 2], fft_magnitude[:len(freq) // 2], signal

# NO BORRAR


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Spectra Visualization")
        self.setGeometry(100, 100, 1200, 800)

        # Main layout
        main_widget = QWidget()
        main_layout = QVBoxLayout()

        # Title input
        title_layout = QHBoxLayout()
        self.title_input = QLineEdit()
        self.title_input.setPlaceholderText("Enter graph title")
        title_layout.addWidget(QLabel("Title:"))
        title_layout.addWidget(self.title_input)

        # Tabs for plots
        self.tab_widget = QTabWidget()

        # Create Spectrum tab with navigation toolbar
        self.spectrum_canvas = self.create_canvas("Frequency (Hz)", "Spectral Amplitude")
        self.spectrum_toolbar = NavigationToolbar(self.spectrum_canvas, self)
        self.remove_edit_parameters_tool(self.spectrum_toolbar)  # Remove the tool
        spectrum_tab = QWidget()
        spectrum_layout = QVBoxLayout()
        spectrum_layout.addWidget(self.spectrum_toolbar)
        spectrum_layout.addWidget(self.spectrum_canvas)
        spectrum_tab.setLayout(spectrum_layout)
        self.tab_widget.addTab(spectrum_tab, "Spectrum")

        # Create FID tab with navigation toolbar
        self.fid_canvas = self.create_canvas("Time (s)", "Signal Amplitude")
        self.fid_toolbar = NavigationToolbar(self.fid_canvas, self)
        self.remove_edit_parameters_tool(self.fid_toolbar)  # Remove the tool
        fid_tab = QWidget()
        fid_layout = QVBoxLayout()
        fid_layout.addWidget(self.fid_toolbar)
        fid_layout.addWidget(self.fid_canvas)
        fid_tab.setLayout(fid_layout)
        self.tab_widget.addTab(fid_tab, "FID")

        # Add spectrum and control layout
        control_layout = QHBoxLayout()

        self.add_button = QPushButton("Add Spectrum")
        self.add_button.clicked.connect(self.open_add_spectrum_dialog)

        self.clear_button = QPushButton("Clear All")
        self.clear_button.clicked.connect(self.clear_all_spectra)

        self.download_button = QPushButton("Download CSV")
        self.download_button.clicked.connect(self.download_csv)

        self.grid_checkbox = QCheckBox("Grid")
        self.grid_checkbox.stateChanged.connect(self.update_plot)

        self.legend_checkbox = QCheckBox("Legend")
        self.legend_checkbox.stateChanged.connect(self.toggle_legend)

        self.title_checkbox = QCheckBox("Title")
        self.title_checkbox.stateChanged.connect(self.update_plot)

        control_layout.addWidget(self.add_button)
        control_layout.addWidget(self.clear_button)
        control_layout.addWidget(self.download_button)
        control_layout.addWidget(self.grid_checkbox)
        control_layout.addWidget(self.legend_checkbox)
        control_layout.addWidget(self.title_checkbox)

        # Spectra list
        self.spectra_list = QListWidget()
        self.spectra_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.spectra_list.customContextMenuRequested.connect(self.show_context_menu)

        main_layout.addLayout(title_layout)
        main_layout.addWidget(self.tab_widget)
        main_layout.addWidget(self.spectra_list)
        main_layout.addLayout(control_layout)

        main_widget.setLayout(main_layout)
        self.setCentralWidget(main_widget)

        # Data storage
        self.spectra_data = []
        self.grid_enabled = False  # Track grid state separately

    def remove_edit_parameters_tool(self, toolbar):
        """Remove the 'Edit axis, curve and image parameters' tool from the toolbar."""
        for action in toolbar.actions():
            if action.text() == "Customize":
                toolbar.removeAction(action)
                break

    def create_canvas(self, xlabel, ylabel):
        figure = Figure()
        canvas = FigureCanvas(figure)
        ax = figure.add_subplot(111)
        ax.set_title("Plot")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        canvas.xlabel = xlabel  # Store default xlabel
        canvas.ylabel = ylabel  # Store default ylabel

        return canvas

    def open_add_spectrum_dialog(self):
        dialog = AddSpectrumDialog(self)
        if dialog.exec_() == QDialog.Accepted:
            params = dialog.get_parameters()
            self.add_spectrum(params)

    def process_spectrum_parameters(self, params):
        # Procesar el vector de tiempo
        time_params = params["time_interval"]
        t = np.linspace(time_params["start"], time_params["stop"], time_params["num"])

        # Procesar el entorno del sistema
        environment_data = params["environment_data"]
        num_me = environment_data["ME"]
        num_ce = environment_data["CE"]
        matrix = environment_data["matrix"]

        spins = []
        for j in range(num_ce):
            sublist = []
            for i in range(num_me):
                num_spins = int(matrix[i][0])  # Primera columna: número de espines
                omega = matrix[i][j + 1]      # Columnas restantes: valores de Omega
                try:
                    omega = float(omega)
                except ValueError:
                    omega = 0.0  # Valor por defecto si no es válido
                sublist.append((num_spins, omega))
            spins.append(sublist)

        # Procesar las tasas de intercambio (Exchange Rates)
        exchange_matrix = params["exchange_data"]
        exchange_rates = []
        has_nonzero_exchange = False  # Bandera para verificar valores no nulos
        for i in range(num_ce):
            row = []
            for j in range(num_ce):
                if i != j:  # Saltar la diagonal
                    try:
                        rate = float(exchange_matrix[i][j])  # Transponer índices
                    except ValueError:
                        rate = 0.0  # Valor por defecto si no es válido
                    row.append(rate)
                    if rate != 0.0:
                        has_nonzero_exchange = True
            exchange_rates.append(row)
        if not has_nonzero_exchange:
            exchange_rates = None  # Si todos los valores de todas las listas son cero, devolver None

        # Procesar los acoplamientos (Couplings)
        j_couplings_matrix = params["j_couplings_data"]
        couplings = [{} for _ in range(num_ce)]
        has_nonzero_couplings = False  # Bandera para verificar valores no nulos
        for i, row in enumerate(j_couplings_matrix):
            me1 = row[0]  # Valor ME 1
            me2 = row[1]  # Valor ME 2
            key = f"{me1}to{me2}"  # Generar clave sin "to" explícita
            for j in range(2, len(row)):  # Ignorar las primeras dos columnas (ME 1, ME 2)
                try:
                    value = float(row[j])
                except ValueError:
                    value = 0.0  # Valor por defecto si no es válido
                couplings[j - 2][key] = value  # Ajustar índice de columna
                if value != 0.0:
                    has_nonzero_couplings = True
        if not has_nonzero_couplings:
            couplings = None  # Si todos los valores de todos los diccionarios son cero, devolver None

        # Procesar Signal Damping Rate, Initial Condition y Observable Operator
        additional_data = params["additional_data"]

        # Tomar valores si están definidos
        try:
            damping_rate = float(additional_data.get("damping_factor", ""))
        except ValueError:
            damping_rate = None  # No definido o no convertible

        initial_condition = additional_data.get("initial_condition", "").strip()
        if not initial_condition:
            initial_condition = None  # No definido

        observable_operator = additional_data.get("observable_operator", "").strip()
        if not observable_operator:
            observable_operator = None  # No definido

        # # Imprimir los datos procesados
        # print("Time vector (t):", t)
        # print("Spins:", spins)
        # print("Exchange Rates:", exchange_rates)
        # print("Couplings:", couplings)
        # print("Signal Damping Rate:", damping_rate)
        # print("Initial Condition:", initial_condition)
        # print("Observable Operator:", observable_operator)

        # Retornar los datos procesados
        return t, spins, exchange_rates, couplings, damping_rate, initial_condition, observable_operator

    def add_spectrum(self, params):
        # Procesar los parámetros
        t, spins, exchange_rates, couplings, damping_rate, initial_condition, observable_operator = self.process_spectrum_parameters(params)

        # Llamar a FTsignal
        freq, freq_magnitude, signal = FTsignal(
            t=t,
            spins=spins,
            couplings=couplings,
            exchange_rates=exchange_rates,
            gamma=damping_rate,
            rho0=initial_condition,
            rhoobs=observable_operator,
        )

        # Guardar signal en los parámetros para uso posterior
        params["signal"] = signal

        # Almacenar los datos del nuevo espectro
        self.spectra_data.append((params["name"], freq, freq_magnitude, params, True))

        # Actualizar las gráficas
        self.update_plot()

        # Añadir el espectro a la lista de espectros
        self.add_spectrum_to_list(params["name"], params)

    def add_spectrum_to_list(self, name, params):
        item = QListWidgetItem(name)
        self.spectra_list.addItem(item)

    def show_context_menu(self, position):
        try:
            item = self.spectra_list.itemAt(position)
            if item:
                menu = QMenu()
                edit_action = menu.addAction("Edit")
                delete_action = menu.addAction("Delete")
                duplicate_action = menu.addAction("Duplicate")  # Nueva opción para duplicar

                # Determinar si el espectro está visible o no
                spectrum_name = item.text()
                spectrum_visible = any(name == spectrum_name and visible for name, _, _, _, visible in self.spectra_data)
                hide_show_action = menu.addAction("Hide" if spectrum_visible else "Show")

                action = menu.exec_(self.spectra_list.mapToGlobal(position))
                if action == edit_action:
                    self.edit_spectrum(spectrum_name)
                elif action == delete_action:
                    self.delete_spectrum(spectrum_name)
                elif action == duplicate_action:
                    self.duplicate_spectrum(spectrum_name)  # Llama a la función para duplicar
                elif action == hide_show_action:
                    self.toggle_spectrum_visibility(spectrum_name)
        except Exception as e:
            print(f"Error in show_context_menu: {e}")

    def duplicate_spectrum(self, name):
        # Encuentra el espectro original por su nombre
        for s_name, freq, freq_magnitude, params, visible in self.spectra_data:
            if s_name == name:
                # Crear un nuevo nombre para el espectro duplicado
                new_name = f"{name} (duplicated)"

                # Crear una copia de los parámetros
                new_params = params.copy()
                new_params["name"] = new_name

                # Añadir el espectro duplicado a la lista
                self.spectra_data.append((new_name, freq, freq_magnitude, new_params, visible))

                # Añadir el espectro duplicado a la lista visual
                self.add_spectrum_to_list(new_name, new_params)

                # Actualizar las gráficas para reflejar el nuevo espectro
                self.update_plot()
                break


    def toggle_spectrum_visibility(self, name):
        for i, (s_name, x, y, params, visible) in enumerate(self.spectra_data):
            if s_name == name:
                # Cambiar el estado de visibilidad
                self.spectra_data[i] = (s_name, x, y, params, not visible)
                break
        self.update_plot()

    def delete_spectrum(self, name):
        self.spectra_data = [data for data in self.spectra_data if data[0] != name]
        self.update_plot()
        for i in range(self.spectra_list.count()):
            if self.spectra_list.item(i).text() == name:
                self.spectra_list.takeItem(i)
                break

    def edit_spectrum(self, name):
        for i, (s_name, _, _, params, visible) in enumerate(self.spectra_data):
            if s_name == name:
                dialog = AddSpectrumDialog(self, editable_name=True)  # Ahora editable_name=True

                # Configurar el diálogo con los datos actuales del espectro
                dialog.name_input.setText(params["name"])
                dialog.selected_color = params["color"]
                dialog.line_style_input.setCurrentText(params["line_style"])
                dialog.marker_input.setCurrentText(params.get("marker", "None"))  # Si no tiene marcador, usar "None"
                dialog.set_time_interval(params.get("time_interval", {"start": 0, "stop": 200, "num": 2000}))
                dialog.set_environment_data(params.get("environment_data", {"ME": 1, "CE": 1, "matrix": [[""]]}))
                dialog.set_exchange_data(params.get("exchange_data", []))
                dialog.set_j_couplings_data(params.get("j_couplings_data", []))
                # dialog.set_additional_data(params.get("additional_data", {}))


                # Configurar la tabla para Signal Damping Rate
                damping_rate = params.get("additional_data", {}).get("damping_factor", 0.0)
                try:
                    dialog.damping_matrix.setItem(0, 0, QTableWidgetItem(str(damping_rate)))
                except AttributeError:
                    print("Error: damping_matrix not found in dialog.")


                # Mostrar el diálogo y aplicar cambios si se acepta
                if dialog.exec_() == QDialog.Accepted:
                    updated_params = dialog.get_parameters()

                    # Obtener el nuevo nombre
                    new_name = updated_params["name"]

                    # Recalcular FTsignal con los parámetros editados
                    t, spins, exchange_rates, couplings, damping_rate, initial_condition, observable_operator = self.process_spectrum_parameters(updated_params)
                    freq, freq_magnitude, signal = FTsignal(
                        t=t,
                        spins=spins,
                        couplings=couplings,
                        exchange_rates=exchange_rates,
                        gamma=damping_rate,
                        rho0=initial_condition,
                        rhoobs=observable_operator,
                    )

                    # Guardar el signal actualizado
                    updated_params["signal"] = signal

                    # Actualizar los datos en self.spectra_data
                    self.spectra_data[i] = (new_name, freq, freq_magnitude, updated_params, visible)

                    # Actualizar el nombre en la lista de espectros
                    for j in range(self.spectra_list.count()):
                        if self.spectra_list.item(j).text() == name:
                            self.spectra_list.item(j).setText(new_name)
                            break

                    # Actualizar las gráficas
                    self.update_plot()

    def create_spectrum_item_widget(self, name, params):
        widget = QWidget()
        layout = QHBoxLayout()

        # Crear un QLabel para mostrar el nombre del espectro
        name_label = QLabel(name)
        layout.addWidget(name_label)

        # Añadir cualquier otro control si es necesario
        # Por ejemplo: botones o sliders para características adicionales

        layout.setContentsMargins(0, 0, 0, 0)
        widget.setLayout(layout)
        return widget

    def update_plot(self):
        try:
            # Configuración de los títulos según la cantidad de espectros
            if len(self.spectra_data) == 1:
                A = "Spectrum"
                B = "FID"
            else:
                A = "Spectra"
                B = "FIDs"

            # Actualizar la gráfica de FID
            fid_ax = self.fid_canvas.figure.axes[0]
            fid_ax.clear()
            fid_ax.set_xlabel(self.fid_canvas.xlabel)
            fid_ax.set_ylabel(self.fid_canvas.ylabel)

            # Dibujar las curvas visibles para FID
            for name, _, _, params, visible in self.spectra_data:
                if visible:
                    t = np.linspace(params["time_interval"]["start"], 
                                    params["time_interval"]["stop"], 
                                    params["time_interval"]["num"])
                    signal = params.get("signal", [])
                    fid_ax.plot(t, signal, label=name, color=params["color"], linestyle=params["line_style"], marker=params["marker"])

            # Configurar la grilla, leyenda y título para ambas gráficas
            if self.grid_checkbox.isChecked():
                fid_ax.grid(True)
            else:
                fid_ax.grid(False)

            if self.legend_checkbox.isChecked():
                fid_ax.legend()

            if self.title_checkbox.isChecked():
                title_text = self.title_input.text()
                fid_ax.set_title(f"{B}: {title_text}" if title_text else f"{B} Plot")
            else:
                fid_ax.set_title("")

            self.fid_canvas.draw()

            # Actualizar la gráfica de Spectrum
            spectrum_ax = self.spectrum_canvas.figure.axes[0]
            spectrum_ax.clear()
            spectrum_ax.set_xlabel(self.spectrum_canvas.xlabel)
            spectrum_ax.set_ylabel(self.spectrum_canvas.ylabel)

            # Dibujar las curvas visibles para Spectrum
            for name, freq, freq_magnitude, params, visible in self.spectra_data:
                if visible:
                    spectrum_ax.plot(freq, freq_magnitude, label=name, color=params["color"], linestyle=params["line_style"], marker=params["marker"])

            # Configurar la grilla, leyenda y título para Spectrum
            if self.grid_checkbox.isChecked():
                spectrum_ax.grid(True)
            else:
                spectrum_ax.grid(False)

            if self.legend_checkbox.isChecked():
                spectrum_ax.legend()

            if self.title_checkbox.isChecked():
                title_text = self.title_input.text()
                spectrum_ax.set_title(f"{A}: {title_text}" if title_text else f"{A} Plot")
            else:
                spectrum_ax.set_title("")

            self.spectrum_canvas.draw()

        except Exception as e:
            print(f"Error in update_plot: {e}")

    def toggle_grid(self):
        self.grid_enabled = self.grid_checkbox.isChecked()
        self.update_plot()

    def toggle_legend(self):
        self.update_plot()

    def toggle_title(self):
        self.update_plot()

    def clear_all_spectra(self):
        # Crear el cuadro de diálogo de confirmación
        reply = QMessageBox.question(
            self,
            "Confirm Clear All",
            "Do you want to clear all the spectra data?",
            QMessageBox.Yes | QMessageBox.Cancel,
            QMessageBox.Cancel,
        )

        # Si el usuario presiona "Yes", borra todos los espectros
        if reply == QMessageBox.Yes:
            self.spectra_data = []
            self.spectra_list.clear()
            for canvas in [self.fid_canvas, self.spectrum_canvas]:
                ax = canvas.figure.axes[0]
                ax.clear()
                ax.set_title("Plot")
                ax.set_xlabel(canvas.xlabel)
                ax.set_ylabel(canvas.ylabel)
                if self.grid_enabled:
                    ax.grid(True)
                canvas.draw()

    def download_csv(self):
        file_path, _ = QFileDialog.getSaveFileName(self, "Save CSV", f"{self.title_input.text()}.csv", "CSV Files (*.csv)")
        if file_path:
            with open(file_path, "w", newline="") as csv_file:
                writer = csv.writer(csv_file)

                # Filtrar solo los datos visibles
                visible_data = [(name, freq, freq_magnitude) for name, freq, freq_magnitude, _, visible in self.spectra_data if visible]

                if not visible_data:
                    QMessageBox.warning(self, "Export Error", "No visible data to export.")
                    return

                # Collect interleaved data
                x_all = list(zip(*[data[1] for data in visible_data]))
                y_all = list(zip(*[data[2] for data in visible_data]))

                # Crear encabezados basados en espectros visibles
                header = []
                for data in visible_data:
                    header.extend([f"X {data[0]}", f"Y {data[0]}"])
                writer.writerow(header)

                # Escribir datos intercalados
                for x_vals, y_vals in zip(x_all, y_all):
                    row = []
                    for xi, yi in zip(x_vals, y_vals):
                        row.extend([xi, yi])
                    writer.writerow(row)

    def closeEvent(self, event):
        reply = QMessageBox.question(
            self, "Exit", "Are you sure you want to exit?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            QApplication.instance().quit()  # Cierra correctamente la aplicación
            event.accept()
        else:
            event.ignore()

class AddSpectrumDialog(QDialog):
    def __init__(self, parent=None, editable_name=True):
        super().__init__(parent)
        self.setWindowTitle("Add Spectrum")
        self.setMinimumWidth(800)  # Ancho mínimo
        self.setMinimumHeight(600)  # Altura mínima
        self.resize(1200, 700)  # Dimensiones iniciales
        self.editable_name = editable_name
        main_layout = QHBoxLayout()  # Use horizontal layout to create two columns

        # First column layout
        column1 = QVBoxLayout()

        # Appearance block
        appearance_group = QGroupBox("Appearance")
        appearance_layout = QVBoxLayout()

        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("Enter spectrum name")
        self.name_input.setReadOnly(not self.editable_name)

        self.color_input = QPushButton("Choose Color")
        self.color_input.clicked.connect(self.select_color)
        self.selected_color = "blue"


        appearance_layout.addWidget(QLabel("Name:"))
        appearance_layout.addWidget(self.name_input)
        appearance_layout.addWidget(QLabel("Color:"))
        appearance_layout.addWidget(self.color_input)

        # Slider para tipo de línea
        self.line_style_input = QComboBox()
        self.line_styles = {
            "Solid": "-", 
            "Dashed": "--", 
            "Dot-Dashed": "-.", 
            "Dotted": ":", 
            "None": "none"  # Nueva opción
        }
        self.line_style_input.addItems(self.line_styles.keys())
        appearance_layout.addWidget(QLabel("Line Style:"))
        appearance_layout.addWidget(self.line_style_input)

        # Slider para markers
        self.marker_input = QComboBox()
        self.markers = {
            "None": "none",
            "Point": ".",
            "Pixel": ",", 
            "Circle": "o", 
            "Square": "s", 
            "Triangle Up": "^", 
            "Triangle Down": "v", 
            "Diamond": "D", 
            "Star": "*"
        }
        self.marker_input.addItems(self.markers.keys())
        appearance_layout.addWidget(QLabel("Marker:"))
        appearance_layout.addWidget(self.marker_input)


        appearance_group.setLayout(appearance_layout)

        # Time Interval block
        time_interval_group = QGroupBox("Time Interval")
        time_interval_layout = QHBoxLayout()

        self.start_input = QSpinBox()
        self.start_input.setRange(0, 10000)
        self.start_input.setPrefix("Start: ")
        self.start_input.setValue(0)

        self.stop_input = QSpinBox()
        self.stop_input.setRange(0, 10000)
        self.stop_input.setPrefix("Stop: ")
        self.stop_input.setValue(200)

        self.num_input = QSpinBox()
        self.num_input.setRange(1, 10000)
        self.num_input.setPrefix("Num: ")
        self.num_input.setValue(2000)

        time_interval_layout.addWidget(self.start_input)
        time_interval_layout.addWidget(self.stop_input)
        time_interval_layout.addWidget(self.num_input)
        time_interval_group.setLayout(time_interval_layout)

        # System Environment block
        environment_group = QGroupBox("System Environment")
        environment_layout = QVBoxLayout()

        self.num_me_input = QSpinBox()
        self.num_me_input.setValue(1)
        self.num_me_input.setMinimum(1)
        self.num_me_input.setPrefix("Number of ME: ")
        self.num_me_input.valueChanged.connect(self.update_environment_matrix)
        self.num_me_input.valueChanged.connect(self.reset_j_couplings_slider)

        self.num_ce_input = QSpinBox()
        self.num_ce_input.setValue(1)
        self.num_ce_input.setMinimum(1)
        self.num_ce_input.setPrefix("Number of CE: ")
        self.num_ce_input.valueChanged.connect(self.update_environment_matrix)
        self.num_ce_input.valueChanged.connect(self.update_exchange_matrix)
        self.num_ce_input.valueChanged.connect(self.update_j_couplings_matrix)

        env_control_layout = QHBoxLayout()
        env_control_layout.addWidget(self.num_me_input)
        env_control_layout.addWidget(self.num_ce_input)

        self.environment_matrix = QTableWidget(1, 2)
        self.update_environment_matrix()

        environment_layout.addLayout(env_control_layout)
        environment_layout.addWidget(self.environment_matrix)
        environment_group.setLayout(environment_layout)

        # Exchange block
        exchange_group = QGroupBox("Exchange")
        exchange_layout = QVBoxLayout()

        self.exchange_matrix = QTableWidget(1, 1)
        self.update_exchange_matrix()

        exchange_layout.addWidget(self.exchange_matrix)
        exchange_group.setLayout(exchange_layout)

        # J-Couplings block
        j_couplings_group = QGroupBox("J-Couplings")
        j_couplings_layout = QVBoxLayout()

        self.couplings_slider = QSpinBox()
        self.couplings_slider.setValue(0)
        self.couplings_slider.setMinimum(0)
        self.couplings_slider.setPrefix("Couplings: ")
        self.couplings_slider.valueChanged.connect(self.update_j_couplings_matrix)

        self.j_couplings_matrix = QTableWidget(0, 4)
        self.update_j_couplings_matrix()

        j_couplings_layout.addWidget(self.couplings_slider)
        j_couplings_layout.addWidget(self.j_couplings_matrix)
        j_couplings_group.setLayout(j_couplings_layout)

        # Signal Damping Factor block
        damping_group = QGroupBox("Signal Damping Factor")
        damping_layout = QVBoxLayout()

        # Crear una tabla para representar Gamma como una matriz
        self.damping_matrix = QTableWidget(1, 1)  # Una fila, una columna
        self.damping_matrix.setHorizontalHeaderLabels([""])  # Sin encabezado de columna
        self.damping_matrix.horizontalHeader().setVisible(False)  # Ocultar encabezado de columna
        self.damping_matrix.setVerticalHeaderLabels(["Γ"])  # Encabezado de fila como Gamma
        self.damping_matrix.setFixedHeight(35)  # Ajustar altura para que no sea grande

        # Insertar valor inicial en la celda
        default_item = QTableWidgetItem("0.0")  # Valor inicial por defecto
        self.damping_matrix.setItem(0, 0, default_item)

        damping_layout.addWidget(self.damping_matrix)
        damping_group.setLayout(damping_layout)

        self.j_couplings_matrix.setFixedHeight(155)  # Reducir altura de J-Couplings
        self.exchange_matrix.setFixedHeight(150)  # Reducir altura de J-Couplings


        # Initial Condition block
        initial_condition_group = QGroupBox("Initial Condition ρ(0)")
        initial_condition_layout = QVBoxLayout()

        self.initial_condition_input = QLineEdit()
        self.initial_condition_input.setPlaceholderText("Default: 90° pulse along y-axis")
        initial_condition_layout.addWidget(self.initial_condition_input)
        initial_condition_group.setLayout(initial_condition_layout)

        # Observable Operator block
        observable_group = QGroupBox("Observable Operator")
        observable_layout = QVBoxLayout()

        self.observable_input = QLineEdit()
        self.observable_input.setPlaceholderText("Default: Magnetization along x-axis")
        observable_layout.addWidget(self.observable_input)
        observable_group.setLayout(observable_layout)

        # Adding groups to layout
        column1.addWidget(appearance_group)
        column1.addWidget(time_interval_group)
        column1.addWidget(environment_group)

        column2 = QVBoxLayout()
        column2.addWidget(exchange_group)
        column2.addWidget(j_couplings_group)
        column2.addWidget(damping_group)
        column2.addWidget(initial_condition_group)
        column2.addWidget(observable_group)

        main_layout.addLayout(column1)
        main_layout.addLayout(column2)

        # Buttons
        button_layout = QVBoxLayout()  # Compact vertical layout

        add_button = QPushButton("Add")
        add_button.clicked.connect(self.accept)
        
        add_array_button = QPushButton("Add Array")
        add_array_button.clicked.connect(self.open_add_array_dialog)

        cancel_button = QPushButton("Cancel")
        cancel_button.clicked.connect(self.reject)

        button_layout.addWidget(add_button)
        button_layout.addWidget(add_array_button)
        button_layout.addWidget(cancel_button)
        button_layout.setAlignment(Qt.AlignCenter)  # Align buttons centrally

        main_layout.addLayout(button_layout)
        self.setLayout(main_layout)

    def open_add_array_dialog(self):
        dialog = AddArrayDialog(
            self,
            environment_matrix=self.get_environment_matrix(),
            exchange_matrix=self.get_exchange_matrix(),
            j_couplings_matrix=self.get_j_couplings_matrix(),
            num_me=self.num_me_input.value(),
            num_ce=self.num_ce_input.value(),
            num_couplings=self.couplings_slider.value()
        )
        dialog.exec_()

    def get_environment_matrix(self):
        matrix = []
        for i in range(self.environment_matrix.rowCount()):
            row = []
            for j in range(self.environment_matrix.columnCount()):
                item = self.environment_matrix.item(i, j)
                row.append(item.text() if item else "")
            matrix.append(row)
        return matrix

    def get_exchange_matrix(self):
        matrix = []
        for i in range(self.exchange_matrix.rowCount()):
            row = []
            for j in range(self.exchange_matrix.columnCount()):
                item = self.exchange_matrix.item(i, j)
                row.append(item.text() if item else "")
            matrix.append(row)
        return matrix

    def get_j_couplings_matrix(self):
        matrix = []
        for i in range(self.j_couplings_matrix.rowCount()):
            row = []
            for j in range(self.j_couplings_matrix.columnCount()):
                item = self.j_couplings_matrix.item(i, j)
                row.append(item.text() if item else "")
            matrix.append(row)
        return matrix

    def set_time_interval(self, time_interval):
        self.start_input.setValue(time_interval.get("start", 0))
        self.stop_input.setValue(time_interval.get("stop", 200))
        self.num_input.setValue(time_interval.get("num", 2000))

    def set_environment_data(self, environment_data):
        self.num_me_input.setValue(environment_data.get("ME", 1))
        self.num_ce_input.setValue(environment_data.get("CE", 1))
        matrix = environment_data.get("matrix", [])
        self.environment_matrix.setRowCount(len(matrix))
        self.environment_matrix.setColumnCount(len(matrix[0]) if matrix else 0)

        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                if j == 0:
                    spin_box = QSpinBox()
                    spin_box.setMinimum(0)
                    spin_box.setValue(int(value))
                    self.environment_matrix.setCellWidget(i, j, spin_box)
                else:
                    item = QTableWidgetItem(value)
                    self.environment_matrix.setItem(i, j, item)

    def set_exchange_data(self, exchange_data):
        self.exchange_matrix.setRowCount(len(exchange_data))
        self.exchange_matrix.setColumnCount(len(exchange_data[0]) if exchange_data else 0)

        for i, row in enumerate(exchange_data):
            for j, value in enumerate(row):
                item = QTableWidgetItem(value)
                self.exchange_matrix.setItem(i, j, item)

    def set_j_couplings_data(self, j_couplings_data):
        self.j_couplings_matrix.clearContents()
        self.j_couplings_matrix.setRowCount(len(j_couplings_data))
        self.j_couplings_matrix.setColumnCount(len(j_couplings_data[0]) if j_couplings_data else 0)

        for i, row in enumerate(j_couplings_data):
            for j, value in enumerate(row):
                if j == 0 or j == 1:  # Columnas ME 1 y ME 2
                    spin_box = QSpinBox()
                    spin_box.setRange(1, self.num_me_input.value())
                    spin_box.setValue(int(value))  # Convertir a entero
                    self.j_couplings_matrix.setCellWidget(i, j, spin_box)
                else:  # Columnas flotantes
                    item = QTableWidgetItem(f"{value:.2f}")
                    self.j_couplings_matrix.setItem(i, j, item)

    def set_additional_data(self, additional_data):
        self.damping_input.setText(additional_data.get("damping_factor", ""))
        self.initial_condition_input.setText(additional_data.get("initial_condition", ""))
        self.observable_input.setText(additional_data.get("observable_operator", ""))

    def select_color(self):
        color = QColorDialog.getColor()
        if color.isValid():
            self.selected_color = color.name()

    def update_environment_matrix(self):
        num_me = self.num_me_input.value()
        num_ce = self.num_ce_input.value()

        self.environment_matrix.setRowCount(num_me)
        self.environment_matrix.setColumnCount(num_ce + 1)

        self.environment_matrix.setHorizontalHeaderLabels(["# of S"] + [chr(65 + i) for i in range(num_ce)])
        for i in range(num_me):
            for j in range(num_ce + 1):
                if j == 0:
                    spin_box = QSpinBox()
                    spin_box.setMinimum(0)
                    spin_box.setValue(0)
                    self.environment_matrix.setCellWidget(i, j, spin_box)
                else:
                    float_item = QTableWidgetItem("")
                    float_item.setTextAlignment(Qt.AlignCenter)
                    self.environment_matrix.setItem(i, j, float_item)
    
    def reset_j_couplings_slider(self):
        self.couplings_slider.setValue(0)

    def update_exchange_matrix(self):
        num_ce = self.num_ce_input.value()

        self.exchange_matrix.setRowCount(num_ce)
        self.exchange_matrix.setColumnCount(num_ce)

        self.exchange_matrix.setHorizontalHeaderLabels([chr(65 + i) for i in range(num_ce)])
        self.exchange_matrix.setVerticalHeaderLabels([chr(65 + i) for i in range(num_ce)])

        for i in range(num_ce):
            for j in range(num_ce):
                item = QTableWidgetItem("0" if i == j else "")
                item.setTextAlignment(Qt.AlignCenter)
                if i == j:
                    item.setFlags(Qt.ItemIsEnabled)
                self.exchange_matrix.setItem(i, j, item)

    def update_j_couplings_matrix(self):
        num_couplings = self.couplings_slider.value()
        num_me = self.num_me_input.value()
        num_ce = self.num_ce_input.value()

        # Ajustar el número de filas y columnas
        self.j_couplings_matrix.setRowCount(num_couplings)
        self.j_couplings_matrix.setColumnCount(num_ce + 2)  # ME 1, ME 2, y columnas para CE

        # Configurar encabezados
        headers = ["ME 1", "ME 2"] + [chr(65 + i) for i in range(num_ce)]
        self.j_couplings_matrix.setHorizontalHeaderLabels(headers)

        for i in range(num_couplings):
            for j in range(num_ce + 2):
                if j == 0 or j == 1:  # Columnas ME 1 y ME 2
                    spin_box = QSpinBox()
                    spin_box.setRange(1, num_me)
                    self.j_couplings_matrix.setCellWidget(i, j, spin_box)
                else:  # Columnas flotantes (J-Couplings)
                    float_item = QTableWidgetItem("")
                    float_item.setTextAlignment(Qt.AlignCenter)
                    self.j_couplings_matrix.setItem(i, j, float_item)

    def get_parameters(self):
        name = self.name_input.text().strip()
        if not name:
            name = "Untitled"  # Asignar nombre por defecto

        environment_matrix = []
        for i in range(self.environment_matrix.rowCount()):
            row = []
            for j in range(self.environment_matrix.columnCount()):
                if j == 0:
                    spin_box = self.environment_matrix.cellWidget(i, j)
                    row.append(str(spin_box.value()) if spin_box else "0")
                else:
                    item = self.environment_matrix.item(i, j)
                    row.append(item.text() if item else "")
            environment_matrix.append(row)

        exchange_matrix = []
        for i in range(self.exchange_matrix.rowCount()):
            row = []
            for j in range(self.exchange_matrix.columnCount()):
                item = self.exchange_matrix.item(i, j)
                row.append(item.text() if item else "0")
            exchange_matrix.append(row)

        j_couplings_data = []
        for i in range(self.j_couplings_matrix.rowCount()):
            row = []
            for j in range(self.j_couplings_matrix.columnCount()):
                if j == 0 or j == 1:  # Columnas ME 1 y ME 2
                    spin_box = self.j_couplings_matrix.cellWidget(i, j)
                    row.append(int(spin_box.value()) if spin_box else 1)
                else:  # Columnas flotantes
                    item = self.j_couplings_matrix.item(i, j)
                    try:
                        row.append(float(item.text()) if item and item.text().strip() else 0.0)
                    except ValueError:
                        row.append(0.0)
            j_couplings_data.append(row)
            # Recuperar el valor del Signal Damping Rate
        try:
            damping_factor = float(self.damping_matrix.item(0, 0).text().strip())
        except (ValueError, AttributeError):
            damping_factor = 0.0  # Valor por defecto si no es válido o no está definido

        return {
            "name": name,
            "color": self.selected_color,
            "line_style": self.line_styles[self.line_style_input.currentText()],  # Obtener estilo de línea seleccionado
            "marker": self.markers[self.marker_input.currentText()],                
            "time_interval": {
                "start": self.start_input.value(),
                "stop": self.stop_input.value(),
                "num": self.num_input.value(),
            },
            "environment_data": {
                "ME": self.num_me_input.value(),
                "CE": self.num_ce_input.value(),
                "matrix": environment_matrix,
            },
            "exchange_data": exchange_matrix,
            "j_couplings_data": j_couplings_data,
            "additional_data": {
                "damping_factor": damping_factor,
                "initial_condition": self.initial_condition_input.text(),
                "observable_operator": self.observable_input.text(),
            },
        }

class AddArrayDialog(QDialog):
    def __init__(self, parent=None, environment_matrix=None, exchange_matrix=None, j_couplings_matrix=None, damping_value_field=None, num_me=1, num_ce=1, num_couplings=0):
        super().__init__(parent)
        self.setWindowTitle("Add Array")

        self.num_me = num_me
        self.num_ce = num_ce
        self.num_couplings = num_couplings
        self.environment_matrix = environment_matrix or []
        self.exchange_matrix = exchange_matrix or []
        self.j_couplings_matrix = j_couplings_matrix or []
        self.input_fields = {}  # Para almacenar referencias a los campos

        # Recuperar valor del Signal Damping Rate
        if damping_value_field and isinstance(damping_value_field, QLineEdit):
            try:
                self.damping_value = float(damping_value_field.text().strip())
            except ValueError:
                self.damping_value = 0.0
        else:
            self.damping_value = 0.0

        main_layout = QHBoxLayout()

        # Larmor Frequencies Group
        larmor_group = QGroupBox("Larmor Frequencies")
        larmor_layout = QVBoxLayout()
        self.input_fields["Larmor Frequencies"] = {}

        for i in range(self.num_me):
            for j in range(self.num_ce):
                key = f"\u03A9_{{{i+1}{chr(65+j)}}}"
                row_label = QLabel(key)

                default_value = QLineEdit(str(self._get_safe_value(self.environment_matrix, i, j + 1)))
                default_value.setReadOnly(True)

                delta_input = QLineEdit()
                delta_input.setPlaceholderText("Enter \u0394")

                slider = QSpinBox()
                slider.setRange(1, 10)

                self.input_fields["Larmor Frequencies"][key] = {
                    "default": default_value,
                    "delta": delta_input,
                    "slider": slider,
                }

                row_layout = QHBoxLayout()
                row_layout.addWidget(row_label)
                row_layout.addWidget(default_value)
                row_layout.addWidget(QLabel("\u00b1"))
                row_layout.addWidget(delta_input)
                row_layout.addWidget(slider)
                larmor_layout.addLayout(row_layout)

        larmor_group.setLayout(larmor_layout)
        main_layout.addWidget(larmor_group)

        # Exchange Rates Group (conditionally displayed)
        if self.num_ce > 1:
            exchange_group = QGroupBox("Exchange Rates")
            exchange_layout = QVBoxLayout()
            self.input_fields["Exchange Rates"] = {}

            for i in range(self.num_ce):
                for j in range(self.num_ce):
                    if i != j:  # Skip diagonal elements
                        key = f"k_{{{chr(65+i)}{chr(65+j)}}}"
                        row_label = QLabel(key)

                        default_value = QLineEdit(str(self._get_safe_value(self.exchange_matrix, i, j)))
                        default_value.setReadOnly(True)

                        delta_input = QLineEdit()
                        delta_input.setPlaceholderText("Enter \u0394")

                        slider = QSpinBox()
                        slider.setRange(1, 10)

                        self.input_fields["Exchange Rates"][key] = {
                            "default": default_value,
                            "delta": delta_input,
                            "slider": slider,
                        }

                        row_layout = QHBoxLayout()
                        row_layout.addWidget(row_label)
                        row_layout.addWidget(default_value)
                        row_layout.addWidget(QLabel("\u00b1"))
                        row_layout.addWidget(delta_input)
                        row_layout.addWidget(slider)
                        exchange_layout.addLayout(row_layout)

            exchange_group.setLayout(exchange_layout)
            main_layout.addWidget(exchange_group)

        # J-Couplings Group (conditionally displayed)
        if self.num_couplings > 0:
            j_couplings_group = QGroupBox("J-Couplings")
            j_couplings_layout = QVBoxLayout()
            self.input_fields["J-Couplings"] = {}

            for i in range(self.num_couplings):
                for j in range(self.num_ce):
                    key = f"J_{{{i+1}{chr(65+j)}}}"
                    row_label = QLabel(key)

                    default_value = QLineEdit(str(self._get_safe_value(self.j_couplings_matrix, i, j + 2)))
                    default_value.setReadOnly(True)

                    delta_input = QLineEdit()
                    delta_input.setPlaceholderText("Enter \u0394")

                    slider = QSpinBox()
                    slider.setRange(1, 10)

                    self.input_fields["J-Couplings"][key] = {
                        "default": default_value,
                        "delta": delta_input,
                        "slider": slider,
                    }

                    row_layout = QHBoxLayout()
                    row_layout.addWidget(row_label)
                    row_layout.addWidget(default_value)
                    row_layout.addWidget(QLabel("\u00b1"))
                    row_layout.addWidget(delta_input)
                    row_layout.addWidget(slider)
                    j_couplings_layout.addLayout(row_layout)

            j_couplings_group.setLayout(j_couplings_layout)
            main_layout.addWidget(j_couplings_group)

        # Signal Damping Rate (always displayed)
        damping_group = QGroupBox("Signal Damping Rate")
        damping_layout = QVBoxLayout()
        self.input_fields["Signal Damping Rate"] = {}

        try:
            damping_value = float(parent.damping_matrix.item(0, 0).text().strip())
        except (ValueError, AttributeError):
            damping_value = 0.0  # Valor por defecto si no es válido o no está definido
        self.damping_value = damping_value

        key = "\u0393"
        row_label = QLabel(key)

        default_value = QLineEdit(str(self.damping_value))
        default_value.setReadOnly(True)

        delta_input = QLineEdit()
        delta_input.setPlaceholderText("Enter \u0394")

        slider = QSpinBox()
        slider.setRange(1, 10)

        self.input_fields["Signal Damping Rate"][key] = {
            "default": default_value,
            "delta": delta_input,
            "slider": slider,
        }

        row_layout = QHBoxLayout()
        row_layout.addWidget(row_label)
        row_layout.addWidget(default_value)
        row_layout.addWidget(QLabel("\u00b1"))
        row_layout.addWidget(delta_input)
        row_layout.addWidget(slider)
        damping_layout.addLayout(row_layout)

        damping_group.setLayout(damping_layout)
        main_layout.addWidget(damping_group)

        # Buttons
        button_layout = QVBoxLayout()
        add_button = QPushButton("Add")
        add_button.clicked.connect(self.process_and_print_arrays)

        cancel_button = QPushButton("Cancel")
        cancel_button.clicked.connect(self.reject)

        button_layout.addWidget(add_button)
        button_layout.addWidget(cancel_button)
        button_layout.setAlignment(Qt.AlignCenter)
        main_layout.addLayout(button_layout)

        self.setLayout(main_layout)
        self.adjustSize()

    def process_and_print_arrays(self):
        self.generated_arrays = {}

        for param_type, param_values in self.input_fields.items():
            for key, fields in param_values.items():
                default_value = float(fields["default"].text())
                try:
                    delta_value = float(fields["delta"].text())
                except ValueError:
                    delta_value = 0

                num_points = fields["slider"].value()

                if delta_value > 0 and num_points > 1:
                    array = np.linspace(default_value - delta_value, default_value + delta_value, num_points)

                    if param_type in ["Larmor Frequencies", "Exchange Rates", "Signal Damping Rate"]:
                        array = np.where(array < 0, 0, array)
                        array = np.unique(array)
                        if np.count_nonzero(array == 0) > 1:
                            array = array[array != 0]
                            array = np.append(array, 0)

                    array = np.sort(array)

                    self.generated_arrays[f"{param_type} - {key}"] = array

        for key, array in self.generated_arrays.items():
            print(f"{key}: {array}")

    def _get_safe_value(self, matrix, row, col):
        try:
            value = matrix[row][col]
            return float(value)
        except (IndexError, ValueError, TypeError):
            return 0




if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


    #Ultima versión funcional