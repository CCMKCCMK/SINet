import csv
import math
import time

class Filter:
    iter_time_step = 10
    freq_range_map = {
        915: (915E6, 50E6),
        433: (433E6, 50E6),
        144: (144E6, 50E6),
    }
    stations_configs = "stations_configs.csv"
    
    # Priority function
    @staticmethod
    def priority_function(current_time, interval):
        # Priority function: y = -t^2 + t
        time_normalized = current_time - interval["start_time"]  # Normalize time to the interval's start time
        duration = interval["end_time"] - interval["start_time"]
        if 0 <= time_normalized <= duration:
            return -time_normalized * (time_normalized - duration)
        return 0  # Priority is 0 outside the interval's time range
    
    @staticmethod
    def station_filter(stations):
        return stations
    
    @staticmethod
    def sat_filter(sats, station):
        # Read station's frequency and mode from station_config.csv
        freq = 433
        mode = "LoRa"
        with open(Filter.stations_configs, "r") as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                if row[0] == station:
                    freq = int(row[4])
                    mode = row[5]
                    break
        freq_range = Filter.freq_range_map[freq][1]
        freq = Filter.freq_range_map[freq][0]

        # Filter out satellites frequency not in range and mode
        filtered = []
        for sat in sats:
            sat_freq = float(sat[3])
            if abs(sat_freq - freq) > freq_range:
                continue
            if sat[4][0]['mode'].lower() != mode.lower():
                continue
            filtered.append(sat)
        return filtered

    # @staticmethod
    # def pass_filter(results):
    #     # Remove passes that didn't fit the criteria
    #     for pass_ in results:
    #         if pass_['end_time'].timestamp() < time.time():
    #             results.remove(pass_)
    #     # find conflicts(overlapping passes) and add them to the conflicts list
    #     conflicts = [] # list of conflicting passes
    #     for i in range(len(results)):
    #         for j in range(i+1, len(results)):
    #             if results[i]['start_time'] < results[j]['end_time'] and results[j]['start_time'] < results[i]['end_time']:
    #                 conflicts.append((results[i], results[j]))

    #     # Remove passes that lose to any higher priority conflict
    #     to_remove = set()
    #     for pass_ in conflicts:
    #         for conflict in conflicts[pass_]:
    #             if pass_['priority'] < conflict['priority']:
    #                 to_remove.add(pass_)
    #                 break

    #     # Remove all identified passes
    #     for pass_ in to_remove:
    #         if pass_ in results:
    #             results.remove(pass_)
    #     return results

    @staticmethod
    # Filter passes based on priorities
    def pass_filter(results):
        # Step 1: Wrap results with satellite ID and timestamps
        current_time = time.time()
        wrapped_results = [
            {
                "satellite": item.get("satellite"),
                "start_time": item["start_time"].timestamp(),
                "end_time": item["end_time"].timestamp(),
                "item": item,
            }
            for item in results
            if item["end_time"].timestamp() >= current_time
        ]

        if not wrapped_results:
            return []

        # Step 2: Find conflicting and non-conflicting intervals
        conflicts = Filter.find_conflicting_intervals(wrapped_results)

        time_range = [t for t in range(math.floor(min(interval['start_time'] for interval in wrapped_results)), math.ceil(max(interval['end_time'] for interval in wrapped_results)), Filter.iter_time_step)]

        # Step 3: Resolve conflicts by selecting the highest-priority interval for each conflict period
        discrete_results = Filter.find_highest_priority_in_conflicts(wrapped_results, conflicts, Filter.priority_function, time_range)

        # Step 4: Merge and change the start end time
        final_results = Filter.aggregate_satellite_results(discrete_results)

        # Step 5: Only return the necessary information: satellite, start_time, end_time, lora, coefficients
        for result in final_results:
            result['item'] = {
            "satellite": result['satellite'],
            "start_time": result['start_time'],
            "end_time": result['end_time'],
            "lora": result['lora'],
            "coefficients": result['coefficients']
            }

        return final_results

    @staticmethod
    def aggregate_satellite_results(discrete_results):
        # Get merged results by satellite
        merged_results = []
        current_satellite = None
        current_start = None
        current_end = None
        current_interval = None
        
        for interval in discrete_results:
            satellite = interval["selected_interval"]["satellite"]
            time = interval["time"]
            current_end = time
            if current_satellite != satellite:
                # Save previous interval if exists
                if current_satellite:
                    current_interval['start_time'] = current_start
                    current_interval['end_time'] = current_end
                    merged_results.append(current_interval)
                # Start new interval
                current_satellite = satellite
                current_interval = interval['selected_interval']['item']
                current_start = time
        
        # Add Back last one
        if current_satellite:
            current_interval['start_time'] = current_start
            current_interval['end_time'] = current_end
            merged_results.append(current_interval)
        return merged_results
    
    # Find conflicting intervals using a sweep line algorithm
    @staticmethod
    def find_conflicting_intervals(results):
        events = []
        for idx, interval in enumerate(results):
            events.append((interval["start_time"], "start", idx))
            events.append((interval["end_time"], "end", idx))

        # Sort events by time, prioritizing 'end' before 'start' for the same time
        events.sort(key=lambda x: (x[0], x[1] == "start"))

        active_intervals = []
        conflicts = {i: set() for i in range(len(results))}

        for time, event_type, idx in events:
            if event_type == "start":
                # Record conflicts with currently active intervals
                if active_intervals:
                    for active_idx in active_intervals:
                        conflicts[idx].add(active_idx)
                        conflicts[active_idx].add(idx)
                active_intervals.append(idx)
            elif event_type == "end":
                active_intervals.remove(idx)

        # Filter to only intervals that have conflicts
        conflicts = {k: v for k, v in conflicts.items() if v}
        return conflicts

    # Step 2: Compute the highest-priority intervals for conflicting groups
    @staticmethod
    def find_highest_priority_in_conflicts(results, conflicts, priority_function, time_range):
        selected_intervals = []

        for time in time_range:
            max_priority = 0
            selected_interval = None

            # Only process intervals involved in conflicts
            for idx, interval in enumerate(results):
                if idx in conflicts:
                    current_priority = priority_function(time, interval)
                    if current_priority > max_priority:
                        max_priority = current_priority
                        selected_interval = interval

            if selected_interval is not None:
                selected_intervals.append({
                    "time": time,
                    "selected_interval": selected_interval,
                    "priority": max_priority
                })
            else:
                for idx, interval in enumerate(results):
                    if idx not in conflicts:
                        if interval["start_time"] <= time <= interval["end_time"]:
                            selected_intervals.append({
                                "time": time,
                                "selected_interval": interval,
                                "priority": priority_function(time, interval)
                            })
                            break

        return selected_intervals

    # Step 3: Combine results for full arrangement
    @staticmethod
    def find_full_arrangement(results, conflicts, priority_function, time_range):
        arrangement = []
        non_conflicting_intervals = [
            interval for idx, interval in enumerate(results) if idx not in conflicts
        ]

        # Add non-conflicting intervals directly
        for interval in non_conflicting_intervals:
            for time in time_range:
                if interval['start_time'] <= time <= interval['end_time']:
                    arrangement.append({
                        "time": time,
                        "selected_interval": interval,
                        "priority": priority_function(time, interval)
                    })

        # Add conflicting intervals (processed separately)
        conflict_specific_result = Filter.find_highest_priority_in_conflicts(results, conflicts, priority_function, time_range)
        arrangement.extend(conflict_specific_result)

        # Sort the full arrangement by time
        arrangement.sort(key=lambda x: x["time"])
        return arrangement
