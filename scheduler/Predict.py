import subprocess
import threading
from queue import Queue
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import json
import requests
from skyfield.api import load, EarthSatellite, wgs84, utc
import numpy as np
from Filter import Filter
import time
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from flask import Flask, request, jsonify
from functools import wraps
import threading
import time
from datetime import datetime
import os
import atexit

# Log print statements to file
LOG_FILE = "log/Predict.txt"
PRED_CONFIG_FILE = "predict_configs.csv"
TLE_FILE = "tles.txt"
TLE_ORIGINAL_FILE = "tles_original.txt"
SAT_CONFIG_FILE = "sat_config.json"
STATION_SAT_BINDING_FILE = "station_sat_bindings.json"
TLE_CUSTOM_DIR = "tle_custom"
TLE_URL = "https://api.tinygs.com/v1/tles.txt"
SATELLITES_URL = "https://api.tinygs.com/v1/satellites"

os.makedirs('log', exist_ok=True)
os.makedirs('rx_data', exist_ok=True)
os.makedirs(TLE_CUSTOM_DIR, exist_ok=True)

class Station:
    def __init__(self):
        self.station = None
        self.latitude = None
        self.longitude = None
        self.altitude = None
        self.online = False
        self.future_passes = Queue()
        self.registered_time = None
        
def require_api_key(f):
    """API 密钥认证装饰器"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        api_key = request.headers.get('X-API-Key')
        if not api_key or api_key != Predict.config['api_key']:
            return jsonify({'error': 'Invalid API key'}), 401
        return f(*args, **kwargs)
    return decorated_function

def load_config():
    """加载配置文件"""
    config = {}
    with open(PRED_CONFIG_FILE, "r") as f:
        for line in f:
            if line.strip():
                key, value = line.strip().split(",")
                config[key] = value
    return config

def process_satellite(sat_data, station_location, t0, t1, ts):
    """Process a single satellite"""
    name, line1, line2, target_frequency, lora = sat_data
    station_location = wgs84.latlon(station_location['latitude'], station_location['longitude'], station_location['altitude'])
    satellite = EarthSatellite(line1, line2, name)  # Recreate the satellite object here
    passes = []

    rough_times = ts.linspace(t0, t1, int((t1.tt - t0.tt) * 24 * 60 // 5) + 5)
    rough_positions = satellite.at(rough_times)
    difference = rough_positions - station_location.at(rough_times)
    
    alt, az, _ = difference.altaz()
    elevations = alt.degrees
    
    for i in range(len(elevations)-1):
        if elevations[i] <= 0 and elevations[i+1] > 0:
            exact_rise = binary_search_crossing(satellite, station_location, 
                                               rough_times[i], rough_times[i+1], ts)
            
            for j in range(i+1, len(elevations)-1):
                if elevations[j] > 0 and elevations[j+1] <= 0:
                    exact_set = binary_search_crossing(satellite, station_location, 
                                                      rough_times[j], rough_times[j+1], 
                                                      ts, rising=False)
                    
                    pass_duration = (exact_set.tt - exact_rise.tt) * 24 * 3600
                    num_samples = int(pass_duration) + 1
                    pass_times = ts.linspace(exact_rise, exact_set, num_samples)
                    
                    with ThreadPoolExecutor(max_workers=4) as executor:
                        doppler_futures = [
                            executor.submit(calculate_doppler, satellite, station_location, t, target_frequency)
                            for t in pass_times
                        ]
                        doppler_shifts = [future.result() for future in as_completed(doppler_futures)]
                    
                    pass_positions = (satellite - station_location).at(pass_times)
                    pass_alt, _, pass_dis = pass_positions.altaz()
                    max_elevation = np.max(pass_alt.degrees)

                    # convert xyz to lat, lon, alt
                    subpoint = satellite.at(pass_times).subpoint()
                    lat_coef = subpoint.latitude.degrees
                    lon_coef = subpoint.longitude.degrees
                    alt_coef = subpoint.elevation.km

                    # fit to a quadratic curve
                    lat_coef = np.polyfit(np.arange(len(lat_coef)), lat_coef, 2)[::-1]
                    lon_coef = np.polyfit(np.arange(len(lon_coef)), lon_coef, 2)[::-1]
                    alt_coef = np.polyfit(np.arange(len(alt_coef)), alt_coef, 2)[::-1]
                    dis_coef = np.polyfit(np.arange(len(pass_dis.km)), pass_dis.km, 8)[::-1]
                    doppler_shifts = np.polyfit(np.arange(len(doppler_shifts)), doppler_shifts, 15)[::-1]
                    
                    passes.append({
                        'satellite': name,
                        'lora': lora,
                        'start_time': exact_rise.utc_datetime(),
                        'start_azimuth': az.degrees[i],
                        'end_time': exact_set.utc_datetime(),
                        'end_azimuth': az.degrees[j],
                        'max_elevation': max_elevation,
                        'coefficients': {
                            'length': num_samples,
                            'time': [exact_rise.tt, exact_set.tt],
                            'lat': lat_coef.tolist(),
                            'lon': lon_coef.tolist(),
                            'alt': alt_coef.tolist(),
                            'dist': dis_coef.tolist(),
                            'doppler': doppler_shifts.tolist()
                        }
                    })
                    break
    return passes

def binary_search_crossing(satellite, station_location, t1, t2, ts, target_elevation=0, rising=True):
    """Find exact time when satellite crosses target elevation using binary search"""
    max_iterations = 60  # Gives sub-second precision
    
    for _ in range(max_iterations):
        tmid = ts.tt_jd((t1.tt + t2.tt) / 2)
        
        difference = satellite - station_location
        alt, _, _ = difference.at(tmid).altaz()
        elevation = alt.degrees
        
        if abs(elevation - target_elevation) < 0.00001:  # Precision threshold
            return tmid
        elif elevation * (1 if rising else -1) > target_elevation * (1 if rising else -1):
            t2 = tmid
        else:
            t1 = tmid
    
    return tmid

def calculate_doppler(satellite, station_location, t, target_frequency):
    """
    Calculate Doppler shift at a given time.

    Parameters:
    - satellite: An object representing the satellite, must support the `at(t)` method.
    - station_location: An object representing the observer's location, must support the `at(t)` method.
    - t: Time at which to calculate the Doppler shift.
    - target_frequency: The frequency of the signal in Hz.

    Returns:
    - The Doppler shift in Hz.
    """
    c = 299792458  # Speed of light in m/s

    # Get positions and velocities of the satellite and observer
    observer_velocity = station_location.at(t).velocity.m_per_s  # in m/s
    satellite_velocity = satellite.at(t).velocity.m_per_s  # in m/s
    observer_position = station_location.at(t).xyz.m  # in m
    satellite_position = satellite.at(t).xyz.m  # in m

    # Calculate the line-of-sight (LOS) unit vector
    los_vector = observer_position - satellite_position
    los_distance = np.linalg.norm(los_vector)  # Distance between satellite and observer
    los_unit_vector = los_vector / los_distance  # Unit vector along LOS

    # Calculate the relative velocity along the LOS
    relative_velocity = np.dot(observer_velocity - satellite_velocity, los_unit_vector)

    # Calculate the Doppler shift
    doppler_shift = - (relative_velocity / c) * target_frequency

    return doppler_shift

class Predict():
    config = load_config()

    """Class to find satellite passes, running as a thread"""
    def __init__(self):
        self.ts = load.timescale()
        self.intervals = 5  # minutes
        self._stations = {}  # Store references to observed objects
        self._new_station = False
        self._executor = None
        self.last_heartbeats = {}  # 存储最后一次心跳时间
        self.servers = [] # 存储所有服务器对象
        
        # 初始化station和卫星绑定关系
        self.station_sat_bindings = {}
        self._bindings_file_mtime = None
        self.load_station_sat_bindings()

        multiprocessing.set_start_method('spawn', force=True)
        self.server2predictQ = multiprocessing.Queue()
        self.predict2serverQ = multiprocessing.Queue()
        
        # 启动心跳检查线程
        self.heartbeat_thread = threading.Thread(target=self._check_heartbeats, name='predict_heartbeat')
        self.heartbeat_thread.daemon = True
        self.queue_handler_thread = threading.Thread(target=self.handle_server_queues, name='predict_queue_handler')
        self.queue_handler_thread.daemon = True
        self._lock = threading.Lock()

    def Print(self, *args, **kwargs):
        if args:
            print(time.ctime() + f' Predict', end=" - ")
        print(*args, **kwargs)
        # with open(LOG_FILE, "a") as f:
        #     if args:
        #         print(time.ctime() + f' Predict', end=" - ", file=f)
        #     print(*args, **kwargs, file=f)
    
    @property
    def executor(self):
        """Lazy initialization of ProcessPoolExecutor"""
        if self._executor is None:
            self._executor = ProcessPoolExecutor(max_workers=multiprocessing.cpu_count())
        return self._executor
    
    def load_station_sat_bindings(self):
        """加载station和卫星的绑定关系，支持文件更新检测"""
        try:
            if os.path.exists(STATION_SAT_BINDING_FILE):
                # 检查文件修改时间
                current_mtime = os.path.getmtime(STATION_SAT_BINDING_FILE)
                
                # 如果文件没有更新，且已经加载过，则跳过
                if (self._bindings_file_mtime is not None and 
                    current_mtime == self._bindings_file_mtime and 
                    self.station_sat_bindings):
                    return
                
                # 加载文件内容
                with open(STATION_SAT_BINDING_FILE, 'r', encoding='utf-8') as f:
                    new_bindings = json.load(f)
                
                # 更新绑定关系和修改时间
                self.station_sat_bindings = new_bindings
                self._bindings_file_mtime = current_mtime
                
                if self._bindings_file_mtime is None:
                    self.Print(f"Loaded {len(self.station_sat_bindings)} station bindings")
                else:
                    self.Print(f"Reloaded {len(self.station_sat_bindings)} station bindings (file updated)")
            else:
                self.station_sat_bindings = {}
                self._bindings_file_mtime = None
                self.Print("No existing station bindings found, starting with empty bindings")
        except Exception as e:
            self.Print(f"Error loading station bindings: {e}")
            # 保持现有绑定关系，不清空
            if not hasattr(self, 'station_sat_bindings'):
                self.station_sat_bindings = {}

    def save_station_sat_bindings(self):
        """保存station和卫星的绑定关系"""
        try:
            with open(STATION_SAT_BINDING_FILE, 'w', encoding='utf-8') as f:
                json.dump(self.station_sat_bindings, f, indent=2, ensure_ascii=False)
            self.Print(f"Saved {len(self.station_sat_bindings)} station bindings")
        except Exception as e:
            self.Print(f"Error saving station bindings: {e}")

    def add_station_sat_binding(self, station_name, sat_prefixes=None, sat_names=None):
        """为station添加卫星绑定关系"""
        if sat_prefixes is None:
            sat_prefixes = []
        if sat_names is None:
            sat_names = []
            
        tle_file = os.path.join(TLE_CUSTOM_DIR, f"{station_name}_tles.txt")
        
        self.station_sat_bindings[station_name] = {
            "sat_prefixes": sat_prefixes,
            "sat_names": sat_names,
            "tle_file": tle_file
        }
        
        self.save_station_sat_bindings()
        self.generate_custom_tle_file(station_name)
        self.Print(f"Added binding for station {station_name}: prefixes={sat_prefixes}, names={sat_names}")
        
    def remove_station_sat_binding(self, station_name):
        """移除station的卫星绑定关系"""
        if station_name in self.station_sat_bindings:
            # 删除对应的TLE文件
            tle_file = self.station_sat_bindings[station_name]["tle_file"]
            if os.path.exists(tle_file):
                os.remove(tle_file)
                
            del self.station_sat_bindings[station_name]
            self.save_station_sat_bindings()
            self.Print(f"Removed binding for station {station_name}")
            return True
        return False

    def generate_custom_tle_files(self):
        """为所有有绑定关系的station生成专用TLE文件，忽略错误继续处理"""
        # 首先检查并重新加载绑定文件
        self.load_station_sat_bindings()
        
        success_count = 0
        error_count = 0
        
        for station_name in self.station_sat_bindings:
            try:
                if self.generate_custom_tle_file(station_name):
                    success_count += 1
                else:
                    error_count += 1
            except Exception as e:
                self.Print(f"Error generating TLE file for station {station_name}: {e}")
                error_count += 1
                continue  # 忽略错误，继续处理下一个station
        
        if success_count > 0 or error_count > 0:
            self.Print(f"Custom TLE generation completed: {success_count} success, {error_count} errors")

    def generate_custom_tle_file(self, station_name):
        """为指定station生成专用TLE文件"""
        if station_name not in self.station_sat_bindings:
            return False
            
        binding = self.station_sat_bindings[station_name]
        tle_file = binding["tle_file"]
        
        # 确保目录存在
        os.makedirs(os.path.dirname(tle_file), exist_ok=True)
        
        # 从原始TLE文件过滤
        source_file = TLE_ORIGINAL_FILE if os.path.exists(TLE_ORIGINAL_FILE) else TLE_FILE
        
        try:
            with open(source_file, 'r') as f:
                lines = f.readlines()
            
            # 按3行一组处理TLE数据
            tle_entries = []
            for i in range(0, len(lines), 3):
                if i + 2 < len(lines):
                    tle_entries.append(lines[i:i+3])
            
            # 根据绑定配置过滤
            filtered_entries = []
            sat_prefixes = binding.get("sat_prefixes", [])
            sat_names = binding.get("sat_names", [])
            
            for entry in tle_entries:
                sat_name = entry[0].strip()
                
                # 检查是否匹配前缀
                prefix_match = any(sat_name.upper().startswith(prefix.upper()) for prefix in sat_prefixes)
                # 检查是否匹配具体名称
                name_match = any(sat_name.upper() == name.upper() for name in sat_names)
                
                if prefix_match or name_match:
                    filtered_entries.append(entry)
            
            # 写入过滤后的TLE文件
            with open(tle_file, 'w') as f:
                for entry in filtered_entries:
                    f.writelines(entry)
            
            self.Print(f"Generated custom TLE file for {station_name}: {len(filtered_entries)} satellites")
            return True
            
        except Exception as e:
            self.Print(f"Error generating custom TLE file for {station_name}: {e}")
            return False

    def predict_for_stations(self, station_names):
        """Predict passes for given stations"""
        predictions_made = False
        for name in station_names:
            if name not in self._stations:
                continue
                
            station = self._stations[name]
            if not station.online:
                continue
                
            try:
                with self._lock:
                    self.predict_for_station(station)
                if not station.future_passes.empty():
                    predictions_made = True
                    self.Print(f"Predictions made for station {name}")
                    for pass_data in station.future_passes.queue:
                        self.Print(pass_data)
                    self.Print('\n')
            except Exception as e:
                self.Print(f"Error predicting for {name}: {str(e)}")
        return predictions_made
    def fetch_sat_data(self):
        """Fetch TLE data and satellite configuration data from the specified URLs and save them to tles.txt and sat_config.json"""
        try:
            # Fetch TLE data
            response = requests.get(TLE_URL, timeout=20)
            response.raise_for_status()  # Raise an error for bad status codes
            
            # 保存原始完整TLE文件
            with open(TLE_ORIGINAL_FILE, "wb") as file:
                file.write(response.content)
                self.Print("Successfully fetched and saved original TLE data")
            
            # 同时保存为当前使用的TLE文件
            with open(TLE_FILE, "wb") as file:
                file.write(response.content)
                self.Print("Successfully fetched and saved TLE data")
            
            # Create tle_history folder if it doesn't exist
            os.makedirs('tle_history', exist_ok=True)
            
            # Check for the latest TLE file in the history folder
            tle_files = [f for f in os.listdir('tle_history') if f.startswith('tles_')]
            store_new_file = True
            
            if tle_files:
                # Sort by creation time (newest first)
                tle_files.sort(key=lambda x: os.path.getctime(os.path.join('tle_history', x)), reverse=True)
                latest_file = tle_files[0]
                file_time = datetime.fromtimestamp(os.path.getctime(os.path.join('tle_history', latest_file)))
                
                # Check if latest file is older than one day
                if (datetime.now() - file_time).days < 1:
                    store_new_file = False
            
            # Store new TLE file in history folder if needed
            if store_new_file:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                history_file_path = os.path.join('tle_history', f'tles_{timestamp}.txt')
                with open(history_file_path, 'wb') as history_file:
                    history_file.write(response.content)
                self.Print(f"Saved TLE data to history file: {history_file_path}")

            # Fetch satellite configuration data
            headers = {
                'accept': 'application/json, text/plain, */*',
                'accept-language': 'zh-CN,zh;q=0.9',
                'cache-control': 'no-cache',
                'pragma': 'no-cache',
                'priority': 'u=1, i',
                'sec-ch-ua': '"Google Chrome";v="143", "Chromium";v="143", "Not A(Brand";v="24"',
                'sec-ch-ua-mobile': '?0',
                'sec-ch-ua-platform': '"Windows"',
                'sec-fetch-dest': 'empty',
                'sec-fetch-mode': 'cors',
                'sec-fetch-site': 'same-site',
                # include client timestamp header if needed by the API
                'x-client-timestamp': 'ZV5YTnBhHW9VVHdJSA=='
            }

            response = requests.get(SATELLITES_URL, headers=headers, timeout=20)
            response.raise_for_status()  # Raise an error for bad status codes
            satellites = response.json()

            # Process satellite configuration data
            sat_config = {}
            for sat in satellites:
                sat_config[sat['displayName']] = {
                    'frequency': sat['configurations'][0]['freq'] * 1e6,
                    'status': sat['status'],
                    'config': sat['configurations']
                }
                if len(sat['configurations']) > 1:
                    self.Print(f"Multiple configurations for {sat['name']}")

            # Save satellite configuration data to file
            with open("sat_config.json", "w") as file:
                json.dump(sat_config, file)
                self.Print("Successfully fetched and saved satellite configuration data")
            
            # 为所有有绑定关系的station生成专用TLE文件
            self.generate_custom_tle_files()

        except requests.exceptions.RequestException as e:
            self.Print(f"Error fetching data: {str(e)}")
                
    def update_predict_interval(self):
        with open(PRED_CONFIG_FILE, 'r') as file:
            lines = file.readlines()
            for line in lines:
                if "predict_interval" in line:
                    return int(line.split(",")[1].strip())
        return 5

    def find_passes(self, sat_config, location, start_dt, station_name):
        """Find all satellite passes"""
        # 检查是否该station有自定义绑定
        tle_file = TLE_FILE  # 默认使用全局TLE文件
        if station_name in self.station_sat_bindings:
            custom_tle_file = self.station_sat_bindings[station_name]["tle_file"]
            if os.path.exists(custom_tle_file):
                tle_file = custom_tle_file
                self.Print(f"Using custom TLE file for station {station_name}: {tle_file}")
            else:
                self.Print(f"Custom TLE file not found for station {station_name}, using default")
        else:
            self.Print(f"No custom TLE file for station {station_name}, using default {TLE_FILE}")
            
        with open(tle_file, 'r') as file:
            lines = file.readlines()
        
        station_lat, station_lon, station_alt = location
        satellites = []
        for i in range(0, len(lines), 3):
            if i + 2 < len(lines):
                try:
                    satellites.append((
                        lines[i].strip(), 
                        lines[i + 1].strip(), 
                        lines[i + 2].strip(), 
                        sat_config[lines[i].strip()]['frequency'],
                        sat_config[lines[i].strip()]['config']
                    ))
                except KeyError:
                    self.Print(f"Satellite {lines[i].strip()} not found in config file")
                    continue

        satellites = Filter.sat_filter(satellites, station_name)
        station_location = {'latitude': station_lat, 'longitude': station_lon, 'altitude': station_alt}
        
        start_dt = start_dt - timedelta(minutes=15) # Add extra time for current passes
        end_dt = start_dt + timedelta(minutes=self.intervals) + timedelta(minutes=55)# Add extra time for satellite low elevation passes

        t0 = self.ts.from_datetime(start_dt)
        t1 = self.ts.from_datetime(end_dt)
        
        all_passes = []
        futures = []
        for sat_data in satellites:
            future = self.executor.submit(
                process_satellite,  # Use the standalone function
                sat_data, station_location, t0, t1, self.ts
            )
            futures.append(future)

        for future in as_completed(futures):
            all_passes.extend(future.result())

        all_passes.sort(key=lambda x: x['start_time'])
        
        for pass_data in all_passes:
            pass_data['coefficients']['time'] = [pass_data['start_time'].timestamp(),pass_data['end_time'].timestamp()]
        
        return all_passes
    
    def predict_for_station(self, station):
        """Predict passes for a single station"""            
        try:
            with open(SAT_CONFIG_FILE, 'r') as file:
                sat_config = json.load(file)
            
            start_time = datetime.utcnow().replace(tzinfo=utc)

            location = (station.latitude, station.longitude, station.altitude)
            # Call find_passes with the frequency range
            results = self.find_passes(sat_config, location, start_time, station.station)
            results = Filter.pass_filter(results)

            if not results:
                self.Print("No passes found")
                return

            # Clear existing queue and add new predictions at once
            station.future_passes.queue.clear()
            station.future_passes.queue.extend(results)

        except Exception as e:
            self.Print(f"Error predicting passes: {e}")
        
    def _check_heartbeats(self):
        """检查心跳状态的后台线程"""
        while True:
            try:
                current_time = time.time()
                for station_name, last_heartbeat in self.last_heartbeats.items():
                    if current_time - last_heartbeat > 180:  # 3分钟没有心跳就标记为离线
                        with self._lock:
                            self._stations[station_name].online = False
                            # self.Print(f"Station {station_name} marked as offline")
                            
            except Exception as e:
                self.Print(f"Heartbeat check error: {str(e)}")
                
            time.sleep(60)  # 每分钟检查一次

    def handle_server_queues(self):
        """Loop to handle messages from server processes via queues."""
        while True:
            try:
                request_id, action, data = self.server2predictQ.get()
                if not action:
                    continue
                
                result = {'status': 'error', 'message': 'Unknown action'}
                
                if action == 'register':
                    station_name = data.get('station')
                    with self._lock:
                        if station_name not in self._stations:
                            s = Station()
                            s.registered_time = datetime.now()
                            s.station = station_name
                            s.online = False
                            self._stations[station_name] = s
                            self.last_heartbeats[station_name] = time.time()
                            result = {'status': 'success', 'message': 'Station registered'}
                        else:
                            self._stations[station_name].online = True
                            result = {'status': 'success', 'message': 'Station already registered'}
                            
                elif action == 'heartbeat':
                    station_name = data.get('station')
                    with self._lock:
                        if station_name in self._stations:
                            st = self._stations[station_name]
                            st.station = station_name
                            st.latitude = float(data.get('latitude', 0.0))
                            st.longitude = float(data.get('longitude', 0.0))
                            st.altitude = float(data.get('altitude', 0.0))
                            st.online = bool(data.get('online', True))
                            self.last_heartbeats[station_name] = time.time()
                            result = {'status': 'success'}
                        else:
                            result = {'status': 'unregistered', 'message': 'Station not registered'}
                            
                elif action == 'get_passes':
                    station_name = data.get('station')
                    if station_name in self._stations:
                        passes = list(self._stations[station_name].future_passes.queue)
                        result = {'status': 'success', 'passes': passes}
                    else:
                        result = {'status': 'error', 'message': 'Station not registered'}
                        
                elif action == 'unregister':
                    station_name = data.get('station')
                    with self._lock:
                        if station_name in self._stations:
                            del self._stations[station_name]
                            del self.last_heartbeats[station_name]
                            result = {'status': 'success', 'message': 'Station unregistered'}
                        else:
                            result = {'status': 'error', 'message': 'Station not found'}
                            
                elif action == 'health':
                    result = {
                        'status': 'success',
                        'time': datetime.now().isoformat(),
                        'stations_count': len(self._stations),
                        'online_stations': sum(1 for s in self._stations.values() if s.online)
                    }
                    
                self.predict2serverQ.put((request_id, result))
                
            except Exception as e:
                self.Print(f"Queue error: {e}")
                try:
                    self.predict2serverQ.put((request_id, {'status': 'error', 'message': str(e)}))
                except:
                    pass
                    
        self.Print("Queue handler thread exiting")
    
    @staticmethod
    def run_server(config, server2predictQ, predict2serverQ):
        from PredictServer import PredictServer
        server = PredictServer(config, server2predictQ, predict2serverQ)
        server.run()
        
    def start(self):
        """Start the prediction thread"""
        self.heartbeat_thread.start()
        self.queue_handler_thread.start()
        self.Print("Prediction server started")

        # Start the prediction server in 3 separate process with different ports
        base_port = int(self.config.get('port', 5500))
        for i in range(1,1+int(self.config.get('servers', 1))):
            config_copy = self.config.copy()
            config_copy['port'] = str(base_port + i)
            p = multiprocessing.Process(
                target=Predict.run_server, 
                args=(config_copy, self.server2predictQ, self.predict2serverQ),
                name=f'predict_server_{i}'
            )
            p.daemon = True
            p.start()
            self.servers.append(p)

        # Start nginx
        self.nginx_setup()
        self.run()

    def nginx_setup(self):
        os.makedirs('temp/client_body_temp', exist_ok=True)
        os.makedirs('temp/proxy_temp', exist_ok=True)
        os.makedirs('temp/fastcgi_temp', exist_ok=True)
        os.makedirs('temp/uwsgi_temp', exist_ok=True)
        os.makedirs('temp/scgi_temp', exist_ok=True)
        os.makedirs('logs', exist_ok=True)  # nginx 默认 error_log 目录
        os.makedirs('log', exist_ok=True)   # pid 文件目录
        nginx_path = self.config.get('nginx_path', 'nginx.exe')
        config_path = os.path.abspath(self.config.get('nginx_config', 'predict_nginx.conf'))

        nginx_config = f"""
        worker_processes  1;
        error_log  off;
        daemon off;
        pid        log/nginx.pid;
        events {{
            worker_connections  1024;
        }}
        http {{
            access_log  off;
            
            client_body_temp_path temp/client_body_temp;
            proxy_temp_path temp/proxy_temp;
            fastcgi_temp_path temp/fastcgi_temp;
            uwsgi_temp_path temp/uwsgi_temp;
            scgi_temp_path temp/scgi_temp;
            upstream predict_backends {{
{chr(10).join(f' server localhost:{int(self.config["port"]) + i};' for i in range(1,1+int(self.config.get("servers", 1))))}
            }}
            server {{
            listen 80;
            listen {self.config.get('port', 5500)};
            server_name localhost;
            location / {{
            proxy_pass http://predict_backends;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto $scheme;
            }}
            }}
        }}
        """

        with open(config_path, 'w') as f:
            f.write(nginx_config)
        self.Print("Nginx config generated")

        # Start nginx with the generated config file on Windows
        if os.name == 'nt':
            try:
                # Start nginx with the new config non-blocking in current working directory
                nginx_cmd = f'cd "{os.path.abspath(os.path.curdir)}" && {nginx_path} -c {config_path}'
                # print(nginx_cmd)
                self.nginx_process = subprocess.Popen(nginx_cmd, shell=True)
                self.Print(f"Nginx started with config: {config_path}")
                
                # Register cleanup handler
                def cleanup_nginx():
                    try:
                        nginx_cmd = f'taskkill /f /t /im nginx.exe'
                        subprocess.run(nginx_cmd, check=True)
                    except Exception as e:
                        self.Print(f"Error stopping nginx during cleanup: {e}")
                        
                atexit.register(cleanup_nginx)
                
            except subprocess.CalledProcessError as e:
                self.Print(f"Failed to start nginx: {e}")
            except FileNotFoundError:
                self.Print("Nginx executable not found at expected location")
        else:
            self.Print("Nginx startup skipped - Windows required")


    def stop(self):
        """Stop the thread"""
        if self._executor:
            self._executor.shutdown(wait=False)
            self._executor = None


    def run(self):
        """Main thread loop"""
        _interval = 0
        last_fetch_time = None
        new_stations = set()  # Track new stations that need immediate prediction

        while True:
            # Utils.check_log_size(LOG_FILE) # Check log file size

            current_time = datetime.utcnow().replace(tzinfo=utc)
            
            # Daily TLE data fetch
            if last_fetch_time is None or (current_time - last_fetch_time).total_seconds() >= 3600 *3:
                last_fetch_time = current_time
                self.fetch_sat_data()


            # Update prediction interval
            self.intervals = self.update_predict_interval()

            # Check for new online stations
            with self._lock:
                for name, station in self._stations.items():
                    if station.online and station.future_passes.empty():
                        new_stations.add(name)

            # Handle new stations immediately
            if new_stations:
                self.Print("Predicting for new stations")
                self.predict_for_stations(new_stations)
                new_stations.clear()

            # Regular interval predictions
            if _interval >= (self.intervals - 1) * 60:
                _interval = 0
                self.Print("Regular prediction update")
                self.predict_for_stations(self._stations.keys())

            time.sleep(10)
            _interval += 10


# Example usage
if __name__ == "__main__":
    predict = Predict()
    try:
        predict.start()
    except KeyboardInterrupt:
        predict.stop()
