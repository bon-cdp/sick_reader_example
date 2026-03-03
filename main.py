import sys
import os
import time
import threading
import multiprocessing
import queue
import json
import csv
import signal
import copy

from pathlib import Path
import ctypes
import numpy as np

# NEW Modbus TCP Server Import
from pyModbusTCP.server import ModbusServer

from analysis.calculations import Calculations
from analysis.process_data import ProcessData
from lidar.get_data import *
from utils.verbosity import configure_print_verbosity

# Determine base path for bundled or development
if hasattr(sys, '_MEIPASS'):
    base_path = sys._MEIPASS
    sys.path.insert(0, base_path)
    sys.path.append(os.path.join(base_path, 'sick_scan_xd', 'python'))
    print(f"Running in bundled mode. Base path: {base_path}")
else:
    base_path = os.path.join(os.path.dirname(os.path.dirname(os.path.join(os.path.abspath(__file__)))), 'src')

# Add the src directory to the PYTHONPATH
sys.path.append(base_path)

class Main():
    def __init__(self):
        """
        Initializes the scanner instances and begins the 2D scanning program.
        
        Parameters:
        ----------
        """
        # Set the library path for the DLL Shared Library
        self.library_path = self.Load_DLL()

        self.shutdown_event = multiprocessing.Event()
        self._shutting_down = False
        self._setup_signal_handlers()
        
        self.load_config()

        # Connect to the PLC
        if self.PLC_connect:
            self.ConnectPLC()

        # Start the scanner processes
        self.start_processes()
        

    def run(self):
        """
        Main loop to check for data from the scanner processes and write to PLC.
        """
        while not self.shutdown_event.is_set():
            # Just check if process is alive, but don't immediately exit
            if not any(p.is_alive() for p in self.processes):
                print(f"[Main] All scanner processes have terminated.")
                break
            
            for i, queue in enumerate(self.queues): # Publishes data from each scanner to the PLC
                if not queue.empty():
                    data = queue.get()
                    if self.PLC_connect:
                        self.plc_write(data, i)  # Pass scanner index for differentiated writing
            time.sleep(0.001)
        self.shutdown()

    def _setup_signal_handlers(self):
        """
        Register signal handlers for clean shutdown on Ctrl+C.
        """
        try:
            signal.signal(signal.SIGINT, self._handle_signal)
        except Exception:
            pass
        if hasattr(signal, "SIGTERM"):
            try:
                signal.signal(signal.SIGTERM, self._handle_signal)
            except Exception:
                pass

    def _handle_signal(self, signum, frame):
        self.shutdown_event.set()
        self.shutdown()

    def shutdown(self):
        """
        Cleanly stop scanner processes and Modbus server.
        """
        if self._shutting_down:
            return
        self._shutting_down = True
        self.shutdown_event.set()

        if self.PLC_connect and hasattr(self, "server"):
            try:
                self.server.stop()
            except Exception:
                pass

        for process in getattr(self, "processes", []):
            if process.is_alive():
                process.terminate()

        for process in getattr(self, "processes", []):
            try:
                process.join(timeout=5)
            except Exception:
                pass


    def Load_DLL(self):
        """
        Loads the required DLL for the SICK LIDAR.
        """
        dll_dir = os.path.join(base_path, "sick_dll", "")
        library_path = [dll_dir, "./", "../"]
        
        if os.name == 'nt':
            try:
                os.add_dll_directory(dll_dir)
            except Exception:
                pass

        print(f"Loading DLL from: {library_path[0]}")
        return library_path
    
    def load_config(self):
        """
        Loads configuration settings from the config.txt file.
        """
        config_file = os.path.join(base_path, 'config', 'config.txt')
        if hasattr(sys, '_MEIPASS'):
            external_config = os.path.join(os.path.dirname(sys.executable), 'config', 'config.txt')
            if os.path.exists(external_config):
                config_file = external_config
        
        with open(config_file, 'r') as f:
            config = json.load(f)
        
        # Universal configuration parameters
            # Computer setup
        self.PLC_address = config['PLC_ADDRESS']
        self.PC_address = config['PC_ADDRESS']
        self.PLC_connect = config['PLC_CONNECT']
        self.adjusted_icon_path = os.path.join(base_path, "graphing", config['ICON_FILE'])

            # General scanner parameters
        self.Dev_Mode_On = config['DEV_MODE_ON']
        self.verbosity = int(config.get('VERBOSITY', 0))
        configure_print_verbosity(self.verbosity)
        self.Calibration_Time = config['CALIBRATION_TIME']
        self.Troughs_Mthd_Params = config['TROUGHS_MTHD_PARAMS']
        self.Intensity_Mthd_Params = config['INTENSITY_MTHD_PARAMS']
        self.Window_Mthd_Params = config['WINDOW_MTHD_PARAMS']
        self.data_refresh_time = config['DATA_REFRESH_TIME']
        self.material_offset = config['MATERIAL_OFFSET']

        # Individual scanner configurations
        self.scanner_configs = config['SCANNER_CONFIGS']


    def ConnectPLC(self):
        """
        NEW
        Starts a Modbus TCP server connection.
        """
        
        # Create server instance
        self.server = ModbusServer(host=self.PC_address, port=502, no_block=True)
        print("Starting Modbus TCP server...")
        self.server.start()
        print("Server is running at: ", self.PC_address, ":502")
        pass

    def start_processes(self):
        """
        Docstring for start_processes
        Starts a separate process for each scanner configuration.
        :param self: Description
        """
        self.processes = []
        self.queues = []
        for i, config in enumerate(self.scanner_configs):
            queue = multiprocessing.Queue()
            self.queues.append(queue)
            # Adjust image_save_path to be relative to the script's graphing folder
            adjusted_image_path = os.path.join(base_path, "output", config['image_name'])
            if hasattr(sys, '_MEIPASS'):
                external_path = os.path.join(os.path.dirname(sys.executable), "output", config['image_name'])
                if os.path.exists(external_path):
                    adjusted_image_path = external_path
                adjusted_image_path = external_path

            #Compile all the configuration arguments for the scanner process
            config_args =  {
                                'scanner_type': config['type'],
                                'dev_mode_on': self.Dev_Mode_On,
                                'calibration_time': self.Calibration_Time, 
                                'troughs_mthd_params': self.Troughs_Mthd_Params, 
                                'intensity_mthd_params': self.Intensity_Mthd_Params, 
                                'window_mthd_params': self.Window_Mthd_Params, 
                                'material_detection_mthd': config['material_detection_mthd'],
                                'image_path': adjusted_image_path,
                                'icon_path': self.adjusted_icon_path,
                                'show_GUI': config['show_GUI'],
                                'data_refresh_time': self.data_refresh_time,
                                'material_offset': self.material_offset,
                                'verbosity': self.verbosity
                            }

            # Set up the sick launch file arguments for thier API based on the type of scanner
            if config["type"] == "picoscan":
                hostname = config['hostname']
                udp_receiver = "udp_receiver_ip:=" + self.PC_address
                nodename = "nodename:=sick_picoscan_" + str(i+1)
                publish_frame_id = "publish_frame_id:=world_1" + str(i+1)
                publish_laserscan_segment_topic = "publish_laserscan_segment_topic:=scan_segment_1" + str(i+1)
                publish_laserscan_fullframe_topic = "publish_laserscan_fullframe_topic:=scan_fullframe_1" + str(i+1)
                imu_topic = "imu_topic:=imu_1" + str(i+1)
                udp_port = "udp_port:=" + str(i+2115)
                imu_udp_port = "imu_udp_port:=" + str(i+7503)

                launch_file_args = [hostname, udp_receiver, nodename, publish_frame_id, 
                                publish_laserscan_segment_topic, publish_laserscan_fullframe_topic, 
                                imu_topic, udp_port, imu_udp_port]
            elif config["type"] == "lms4xxx":
                hostname = config['hostname']
                cloud_topic = "cloud_topic:=cloud_" + str(i+1)
                laserscan_topic = "publish_laserscan_topic:=scan_" + str(i+1)
                frame_id = "publish_frame_id:=world_" + str(i+1)
                nodename = "nodename:=sick_lms4xxx_" + str(i+1)

                launch_file_args = [hostname, cloud_topic, laserscan_topic, frame_id, nodename]
            
            #Create and start the scanner (data-only) process
            if config_args['show_GUI']:
                gui_queue = multiprocessing.Queue(maxsize=3)
                control_queue = multiprocessing.Queue(maxsize=10)
            else:
                gui_queue = None
                control_queue = None

            process = multiprocessing.Process(target=run_scanner, args=(self.library_path, launch_file_args, queue, config_args, i, self.shutdown_event, gui_queue, control_queue))
            self.processes.append(process)
            process.start()

            # If GUI is enabled, start a separate GUI process
            if config_args['show_GUI']:
                gui_process = multiprocessing.Process(target=run_gui_process, args=(gui_queue, control_queue, config_args, i, self.shutdown_event))
                self.processes.append(gui_process)
                gui_process.start()

    def plc_write(self, plc_data, scanner_index):
            """
            **New Code**
            Uses Modbus TCP to write data to holding registers that
            can be read through any PLC that supports Modbus TCP.
            """
            #Area is rounded to nearest integer (cm^2)
            area = round(plc_data[0])
            #Misalignment is passed directly as an integer (0-4 for different states)
            misalign = plc_data[1]
            #Height is rounded to the nearest integer (cm)
            height = round(plc_data[2])
            #CoG x-coordinate is rounded to nearest integer and scaled by 100 (cm)
            cog_x = round(plc_data[3]*100)
            
            # Write to different register blocks for each scanner
            base_register = 10 + scanner_index * 4  # 4 registers per scanner.
            self.server.data_bank.set_holding_registers(base_register, [area, misalign, height, cog_x])

            print(f"[OUTPUT] Scanner {scanner_index + 1} Data Written to PLC - Area: {area} cm², Misalign: {misalign}, Height: {height} cm, CoG_X: {cog_x} cm")

class _2D_Scanner:
    def __init__(self, library_path, launch_file_args, queue, config_args, scanner_index, shutdown_event, gui_queue=None, control_queue=None):

        self.total_start_time = 0.00
        self.calibration_timer = 0.00
        self.scanner_type = config_args['scanner_type']
        self.dev_mode_on = config_args['dev_mode_on']
        self.calibration_time = config_args['calibration_time']
        self.material_detection_mthd = config_args['material_detection_mthd']
        self.troughs_mthd_params = config_args['troughs_mthd_params']
        self.intensity_mthd_params = config_args['intensity_mthd_params']
        self.window_mthd_params = config_args['window_mthd_params']

        self.library_path = library_path
        self.launch_file_args = launch_file_args
        self.queue = queue
        self.gui_queue = gui_queue  # multiprocessing.Queue for sending data to GUI process
        self.control_queue = control_queue  # multiprocessing.Queue for GUI -> scanner control messages
        self.image_save_path = config_args['image_path']
        os.makedirs(os.path.dirname(self.image_save_path), exist_ok=True)
        self.icon_path = config_args['icon_path']
        self.scanner_index = scanner_index
        self.data_refresh_time = config_args['data_refresh_time']
        self.material_offset = config_args['material_offset']
        self.shutdown_event = shutdown_event

        self.show_GUI = config_args['show_GUI']

        # Create objects for the classes
        self.process_data = ProcessData()
        self.calculations = Calculations()
        self.collector = LidarDataCollector(self.library_path, self.data_refresh_time, self.scanner_type)

        #Start the data collection
        self.StartDataCollection()

        # Setup run loop
        self._stop_event = threading.Event()
        self._loop_thread = None
        self._last_gui_publish = 0.0
        self._scanner_alive = True  # Flag indicating scanner is still connected
        self._loop_thread = threading.Thread(target=self._run_loop_thread, daemon=True)
        self._loop_thread.start()

        # Performance diagnostics (print every 20 successful iterations)
        self._perf_iter = 0
        self._perf_collect_acc = 0.0
        self._perf_process_acc = 0.0
        self._successful_output_total = 0
        self._rate_last_time = time.perf_counter()
        self._rate_last_outputs = 0

        # CSV logging for non-GUI dev mode
        if not self.show_GUI and self.dev_mode_on:
            self.start_csv_write()

        # Set configuration variables for the scanners
        self.misalign_message = 0.0
        self.CoG = (0, 0)

        # Start off by calibrating the conveyor
        self.calibrated = False

    def _run_loop_thread(self):
        """Thread target for continuous processing with callback-based data collection in both GUI and non-GUI modes."""
        print(f"[Scanner {self.scanner_index}] _run_loop_thread STARTED")
        consecutive_failures = 0
        max_consecutive_failures = 10

        while not self._stop_event.is_set() and not self.shutdown_event.is_set():
            try:
                collect_start = time.perf_counter()
                has_data = self.collector.wait_for_data(timeout_sec=5.0)
                collect_elapsed = time.perf_counter() - collect_start

                if has_data:
                    process_start = time.perf_counter()
                    self.Run()
                    process_elapsed = time.perf_counter() - process_start

                    self._perf_iter += 1
                    self._perf_collect_acc += collect_elapsed
                    self._perf_process_acc += process_elapsed
                    if self._perf_iter % 20 == 0:
                        avg_collect_ms = (self._perf_collect_acc / 20.0) * 1000.0
                        avg_process_ms = (self._perf_process_acc / 20.0) * 1000.0
                        avg_total_ms = avg_collect_ms + avg_process_ms
                        now_rate = time.perf_counter()
                        elapsed_rate = now_rate - self._rate_last_time
                        output_delta = self._successful_output_total - self._rate_last_outputs
                        outputs_per_sec = (output_delta / elapsed_rate) if elapsed_rate > 1e-9 else 0.0
                        print(f"[Scanner {self.scanner_index}] PERF iter={self._perf_iter} collect_avg={avg_collect_ms:.2f}ms process_avg={avg_process_ms:.2f}ms total_avg={avg_total_ms:.2f}ms outputs_per_sec={outputs_per_sec:.2f}")
                        self._rate_last_time = now_rate
                        self._rate_last_outputs = self._successful_output_total
                        self._perf_collect_acc = 0.0
                        self._perf_process_acc = 0.0

                    consecutive_failures = 0
                else:
                    consecutive_failures += 1
                    if consecutive_failures >= max_consecutive_failures:
                        print(f"[Scanner {self.scanner_index}] ERROR: {max_consecutive_failures} consecutive failures, marking scanner as disconnected")
                        self._scanner_alive = False
                        break
                    time.sleep(0.1)
            except Exception as e:
                print(f"[Scanner {self.scanner_index}] ERROR in run loop: {e}, line: {sys.exc_info()[-1].tb_lineno}")
                consecutive_failures += 1
                if consecutive_failures >= max_consecutive_failures:
                    print(f"[Scanner {self.scanner_index}] ERROR: {max_consecutive_failures} consecutive failures, marking scanner as disconnected")
                    self._scanner_alive = False
                    break
                time.sleep(0.5)

        print(f"[Scanner {self.scanner_index}] _run_loop_thread EXITED")

    def stop_loop(self):
        self._stop_event.set()
        if self._loop_thread and self._loop_thread.is_alive():
            self._loop_thread.join(timeout=5)

    def shutdown(self):
        try:
            self.stop_loop()
        except Exception:
            pass
        try:
            self.collector.stop()
        except Exception:
            pass

    def Run(self):
        try:
            # Drain control messages from GUI (e.g., material method change)
            self._drain_control_messages()

            # Thread-safe read of data from collector
            with self.collector._data_lock:
                px = self.collector.plot_points_x
                py = self.collector.plot_points_y
                pi = self.collector.plot_points_i

            if len(px) == 0:
                return None

            # Filter center-axis mounting bracket artifact (points at x~0)
            mask = np.abs(np.array(px)) > 0.002
            px, py, pi = np.array(px)[mask], np.array(py)[mask], np.array(pi)[mask]

            # Convert the data to a list of tuples
            self.points_data_set = list(zip(py, px, pi))

            # Check if the conveyor is calibrated; calibrate if not
            if not self.calibrated:
                self.calibration_routine()
                return None
            # self.data_collect_end_time = time.time()
            # print(f"Data Collection Time: {self.data_collect_end_time - self.total_start_time} seconds")

            # Get the set of points for the graph and conveyor using the defined detection method
            args = [self.calibrated_conveyor_set, self.points_data_set, 
                    self.material_detection_mthd, self.troughs_mthd_params, 
                    self.intensity_mthd_params, self.window_mthd_params,
                    self.i_avg, self.i_std_dev, self.y_std_dev,
                    self.material_offset]
            
            result_list = self.process_data.find_material(args)

            self.points_set, self.conveyor_set, self.minima, self.smoothed_scan = result_list

            # self.data_process_end_time = time.time()
            # print(f"Data Processing Time: {self.data_process_end_time - self.data_collect_end_time} seconds")

            #Ensures that a conveyor has been detected and is always present.
            assert len(self.conveyor_set) > 0, f"No conveyor detected (scanner={self.scanner_index}, input_points={len(self.points_data_set)})."

            # Run the calculation for area if there are points to process
            if self.points_set != []:

                # Calculate area of the graph based on the data
                self.area = float(self.calculations.polygon_area(self.points_set))

                # Calculate the Center of Gravity (CoG) if area is significant
                if self.area > 100:
                    self.CoG = self.calculations.get_CoG(self.points_set)
                # Calculate the height of the cargo
                self.height, self.highest_point = self.calculations.get_max_height(self.points_set, self.global_minimum)

                self.area_left_bound = self.minima[0][0]
                self.area_right_bound = self.minima[-1][0]
            else:
                self.area = 0.0
                self.CoG = (0.0, 0.0)
                self.height = 0.0
                self.highest_point = []
                self.area_left_bound = 0
                self.area_right_bound = 0
            
            # self.calculations_end_time = time.time()
            # print(f"Calculations Time: {self.calculations_end_time - self.data_process_end_time} seconds")

            # Publish data for GUI rendering (time-based throttle)
            if self.show_GUI and self.gui_queue is not None:
                now = time.time()
                if now - self._last_gui_publish >= self.data_refresh_time:
                    self._publish_gui_payload()
                    self._last_gui_publish = now

            # Prepare data to send to the PLC on the main process
            plc_data = [self.area, self.misalign_message, self.height, self.CoG[0]]

            # If a file write is required for testing, write the data to a csv file
            if self.dev_mode_on and not self.show_GUI:
                self.log_data(plc_data)

            if plc_data is not None:
                self.total_start_time = time.time()
                # Ensures that there is a conveyor that has been processed to draw for the display.
                if len(self.conveyor_set) > 0:
                    self.queue.put(plc_data)
                    self._successful_output_total += 1

            return plc_data

        except Exception as e:
            print(f"[Scanner {self.scanner_index}] Error in Run(): {e}, line: {sys.exc_info()[-1].tb_lineno}")
            return None

    def _drain_control_messages(self):
        """Consumes GUI control messages and applies runtime configuration changes."""
        if self.control_queue is None:
            return

        while True:
            try:
                message = self.control_queue.get_nowait()
            except queue.Empty:
                break
            except Exception:
                break

            if not isinstance(message, dict):
                continue

            new_method = message.get('material_detection_mthd')
            if isinstance(new_method, str) and new_method in ("window", "troughs", "intensity"):
                if new_method != self.material_detection_mthd:
                    self.material_detection_mthd = new_method
                    print(f"[Scanner {self.scanner_index}] Material method updated to: {new_method}")

    def _publish_gui_payload(self):
        """Sends processed data to the GUI process via multiprocessing.Queue."""
        gui_payload = {
            'calibrated_conveyor_set': copy.deepcopy(self.calibrated_conveyor_set),
            'conveyor_set': copy.deepcopy(self.conveyor_set),
            'points_set': copy.deepcopy(self.points_set),
            'minima': copy.deepcopy(self.minima),
            'smoothed_scan': copy.deepcopy(self.smoothed_scan),
            'points_data_set': copy.deepcopy(self.points_data_set),
            'area': self.area,
            'CoG': self.CoG,
            'height': self.height,
            'highest_point': copy.deepcopy(self.highest_point),
            'area_left_bound': self.area_left_bound,
            'area_right_bound': self.area_right_bound,
            'global_minimum': self.global_minimum,
            'calibrated_edges': copy.deepcopy(self.calibrated_edges),
            'calibration_complete': True,
        }
        if self.gui_queue is not None:
            # Drop old frames if queue is full — GUI will always render latest
            if self.gui_queue.full():
                try:
                    self.gui_queue.get_nowait()
                except Exception:
                    pass
            try:
                self.gui_queue.put_nowait(gui_payload)
            except Exception:
                pass
        
    def calibration_routine(self):
        """
        Performs the calibration routine for the conveyor.
        """
        # Start calibration if not already started
        if self.calibration_timer == 0.00:

            print(f"[Scanner {self.scanner_index}] Starting calibration... (duration: {self.calibration_time}s)")

            self.calibration_start_time = time.time()  # Start calibration timer

            self.calibration_point_sets = []

        # Thread-safe read of data from collector
        with self.collector._data_lock:
            cal_px = self.collector.plot_points_x
            cal_py = self.collector.plot_points_y
            cal_pi = self.collector.plot_points_i

        # Filter center-axis mounting bracket artifact
        if len(cal_px) > 0:
            mask = np.abs(np.array(cal_px)) > 0.002
            cal_px, cal_py, cal_pi = np.array(cal_px)[mask], np.array(cal_py)[mask], np.array(cal_pi)[mask]

        # Calibrate conveyor and update edges
        calibration_point_set = self.process_data.calibration_instance(cal_px, cal_py, cal_pi)
        
        if calibration_point_set != []:
            self.calibration_point_sets.append(calibration_point_set)

        self.calibration_timer = time.time() - self.calibration_start_time

        if self.calibration_timer >= self.calibration_time:
            
            result_list = self.process_data.calibrate_conveyor(self.calibration_point_sets)
            self.calibrated_conveyor_set, self.calibrated_edges, self.calibrated_std_devs, self.calibrated_intensity_set, self.i_avg, self.i_std_dev = result_list
            
            if self.calibrated_conveyor_set == []:
                print(f"[Scanner {self.scanner_index}] Calibration failed: No conveyor detected. Trying again...")
                self.calibration_timer = 0.00  # Reset calibration timer for future use
                self.calibrated = False
                return

            self.y_std_dev = sum(std_dev for std_dev in self.calibrated_std_devs) / len(self.calibrated_std_devs)
            
            # if self.dev_mode_on and self.show_GUI:
            #     self.display.calibrate_intensity_plot(self.calibrated_intensity_set, self.i_avg, self.i_std_dev)

            self.global_minimum = self.process_data.get_lowest(self.calibrated_conveyor_set)[1]

            print(f"[Scanner {self.scanner_index}] Calibration complete!")
            
            self.calibrated = True
            # Signal the GUI process that calibration is complete
            if self.show_GUI and self.gui_queue is not None:
                try:
                    self.gui_queue.put_nowait({'calibration_complete': True})
                except Exception:
                    pass

            self.calibration_timer = 0.00  # Reset calibration timer for future use
        
    def start_csv_write(self):
        """
        Starts data collection by creating a CSV file and enabling data logging.
        """
        from datetime import datetime

        # Generate filename with timestamp
        timestamp = datetime.now().strftime("%Y_%m_%d_%H-%M-%S")
        output_dir = os.path.join(os.path.dirname(self.image_save_path), "..", "output")
        os.makedirs(output_dir, exist_ok=True)
        filename = os.path.join(output_dir, f"scanner_{self.scanner_index + 1}_data_{timestamp}.csv")
        
        # Open CSV file and create writer
        self.csv_file = open(filename, 'w', newline='')
        self.csv_writer = csv.writer(self.csv_file)
        
        # Write header
        self.csv_writer.writerow(["Timestamp", "Area (cm²)", "Misalignment", "Height (cm)", "CoG_X (cm)"])

        self.data_collection_active = True
        
        print(f"Data collection started: {filename}")

    def log_data(self, plc_data):
        """
        Logs PLC data to CSV file if collection is active.

        Parameters:
        plc_data (list): [area, misalign, height, cog_x]
        """
        if self.data_collection_active and self.csv_writer:
            from datetime import datetime

            timestamp = datetime.now().strftime("%H-%M-%S.%f")[:-3]
            row = [timestamp] + plc_data
            self.csv_writer.writerow(row)
            self.csv_file.flush()  # Ensure data is written immediately
        

    def StartDataCollection(self):
        """
        Starts the data collection for all of the LiDARs.
        """
        Path = os.path.join(base_path, "sick", "launch")  # Path to the sick launch files
        if self.scanner_type == "picoscan":
            arguments = [os.path.join(Path, "sick_picoscan.launch")]
        elif self.scanner_type == "lms4xxx":
            arguments = [os.path.join(Path, "sick_lms_4xxx.launch")]
        arguments += self.launch_file_args
        self.collector.start(" ".join(arguments))
        pass

def run_scanner(library_path, launch_file_args, plc_queue, config_args, scanner_index, shutdown_event, gui_queue=None, control_queue=None):
    """
    Data-only scanner process. Never imports tkinter or matplotlib.
    Sends gui_payloads to gui_queue for the separate GUI process to render.
    """
    configure_print_verbosity(config_args.get('verbosity', 0))
    print(f"[Scanner {scanner_index}] run_scanner process started (data only), show_GUI={config_args['show_GUI']}")

    scanner = _2D_Scanner(library_path, launch_file_args, plc_queue, config_args, scanner_index, shutdown_event, gui_queue=gui_queue, control_queue=control_queue)

    # Keep the process alive until shutdown
    try:
        while not shutdown_event.is_set():
            if not scanner._scanner_alive:
                print(f"[Scanner {scanner_index}] Scanner disconnected. Shutting down.")
                shutdown_event.set()
                break
            time.sleep(0.1)
    finally:
        scanner.shutdown()


def _render_frame(display, gui_payload, image_save_path, render_count):
    """
    Renders a single frame using the Display instance.
    Extracted from the old _2D_Scanner.run_display() method.
    Returns the misalign_message value.
    """
    calibrated_conveyor_set = gui_payload['calibrated_conveyor_set']
    conveyor_set = gui_payload['conveyor_set']
    points_set = gui_payload['points_set']
    minima = gui_payload['minima']
    smoothed_scan = gui_payload['smoothed_scan']
    points_data_set = gui_payload['points_data_set']
    area = gui_payload['area']
    cog = gui_payload['CoG']
    height = gui_payload['height']
    highest_point = gui_payload['highest_point']
    area_left_bound = gui_payload['area_left_bound']
    area_right_bound = gui_payload['area_right_bound']
    global_minimum = gui_payload['global_minimum']
    calibrated_edges = gui_payload['calibrated_edges']

    # Clear the plot and redraw
    display.ax.clear()

    # Display the conveyor on the graph if selected
    display.make_conveyor(calibrated_conveyor_set, conveyor_set, points_set, minima, smoothed_scan, points_data_set)

    if points_set != []:
        # Display the polygon of the cargo on the graph if there is cargo
        for point_set in points_set:
            display.draw_polygon(point_set)

    # Calculate the misalignment of the conveyor and display a message if selected
    misalign_message = display.get_misalign(conveyor_set, calibrated_edges)

    # Display the area message on the graph if selected
    display.graph_area(area)

    # Display CoG if area is significant and selected
    if area > 100 and display.show_CoG and len(highest_point) > 1:
        display.draw_CoG(cog[0], highest_point[1], global_minimum)

    # Display cargo height if selected
    display.graph_height(height, area, highest_point, area_left_bound, area_right_bound)

    display.ax.legend()

    # Redraw the canvas
    display.canvas.draw()

    # Publish the plot to a jpg file for streaming to HMI (throttled to every 5th render)
    render_count[0] += 1
    if render_count[0] % 5 == 0:
        display.fig.savefig(image_save_path, format="jpeg")

    return misalign_message


def run_gui_process(gui_queue, control_queue, config_args, scanner_index, shutdown_event):
    """
    Runs the GUI in its own process, completely separate from the SICK library.
    This process never imports sick_scan_api — it only renders data from gui_queue.
    """
    import tkinter as tk
    from graphing.display import Display

    configure_print_verbosity(config_args.get('verbosity', 0))
    print(f"[GUI {scanner_index}] GUI process started")

    root = tk.Tk()
    root.title(f"2D Scanner {scanner_index + 1}")

    display = Display(root, config_args['data_refresh_time'],
                      config_args['image_path'], config_args['icon_path'],
                      config_args['material_detection_mthd'],
                      config_args['dev_mode_on'], scanner_index)
    display.calibrated = False
    display.toggle_calibrating_screen(True)
    last_method_sent = [display.material_method.get()]

    render_count = [0]
    gui_perf_count = [0]
    gui_render_acc = [0.0]
    gui_loop_acc = [0.0]

    def poll_and_render():
        loop_start = time.perf_counter()
        if shutdown_event.is_set():
            try:
                root.quit()
            except Exception:
                pass
            return

        # Push material detection method changes to scanner process
        if control_queue is not None:
            current_method = display.material_method.get()
            if current_method != last_method_sent[0]:
                try:
                    control_queue.put_nowait({'material_detection_mthd': current_method})
                    last_method_sent[0] = current_method
                except Exception:
                    pass

        # Drain queue to latest payload
        payload = None
        while not gui_queue.empty():
            try:
                payload = gui_queue.get_nowait()
            except Exception:
                break

        if payload is not None:
            # Handle calibration-only signals (no conveyor_set yet)
            if payload.get('calibration_complete') and not display.calibrated:
                display.calibrated = True
                display.toggle_calibrating_screen(False)

            # Render data frames (only after calibration, and only if data is present)
            if display.calibrated and 'conveyor_set' in payload:
                try:
                    render_start = time.perf_counter()
                    _render_frame(display, payload, config_args['image_path'], render_count)
                    render_elapsed = time.perf_counter() - render_start
                    loop_elapsed = time.perf_counter() - loop_start

                    gui_perf_count[0] += 1
                    gui_render_acc[0] += render_elapsed
                    gui_loop_acc[0] += loop_elapsed
                    if gui_perf_count[0] % 20 == 0:
                        avg_render_ms = (gui_render_acc[0] / 20.0) * 1000.0
                        avg_loop_ms = (gui_loop_acc[0] / 20.0) * 1000.0
                        print(f"[GUI {scanner_index}] PERF iter={gui_perf_count[0]} render_avg={avg_render_ms:.2f}ms loop_avg={avg_loop_ms:.2f}ms")
                        gui_render_acc[0] = 0.0
                        gui_loop_acc[0] = 0.0

                    # Log data if collection is active in the display
                    if display.data_collection_active:
                        plc_data = [payload['area'], 0, payload['height'], payload['CoG'][0]]
                        display.log_data(plc_data)
                except Exception as e:
                    print(f"[GUI {scanner_index}] Error in _render_frame: {e}, line: {sys.exc_info()[-1].tb_lineno}")

        # Schedule next poll
        refresh = max(display.data_refresh_time, 0.01)
        root.after(int(refresh * 1000), poll_and_render)

    def _on_close():
        shutdown_event.set()
        try:
            root.quit()
            root.destroy()
        except Exception:
            pass

    root.protocol("WM_DELETE_WINDOW", _on_close)
    # Guard <Destroy> binding to only fire for the root window itself
    root.bind("<Destroy>", lambda e: shutdown_event.set() if e.widget == root else None)

    poll_and_render()
    root.mainloop()
    print(f"[GUI {scanner_index}] GUI process exited")


if __name__ == "__main__":
    app = Main()
    try:
        app.run()
    except KeyboardInterrupt:
        app.shutdown()