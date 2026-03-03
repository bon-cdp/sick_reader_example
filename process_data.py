"""
This module provides functions for processing and analyzing scan data from a conveyor belt system.
"""
import math
import sys
import numpy as np
from scipy.signal import savgol_filter

class ProcessData:
    """
    This class provides functions for processing and analyzing scan data from a conveyor belt system.
    """
    def __init__(self):
        """
        Initializes the ProcessData class, setting up the client for communication with the PLC.
        """
        #self.client = None
        self.server = None


    def max_indices(self, points):
        """
        Finds the indices of the two consecutive points with the maximum distance 
        between them in a list of points.

        Parameters:
        - points: List of tuples (x, y) representing points

        Returns:
        - List of two indices corresponding to the maximum distances
        """
        distances = []
        
        # Calculate distances between consecutive points
        for i in range(len(points) - 1):
            x1, y1 = points[i]
            x2, y2 = points[i + 1]
            distance = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
            distances.append(distance)
        
        # Return the indices of the two largest distances
        return sorted(range(len(distances)), key=lambda k: distances[k], reverse=True)[:2]


    def get_edges(self, points):
        """
        Gets the edges of the conveyor belt based on the points with maximum distances.

        Parameters:
        - points: List of tuples (x, y) representing points

        Returns:
        - List of two points representing the edges of the conveyor belt
        """
        max_indices = self.max_indices(points)
        return [points[max_indices[0] + 1], points[max_indices[1]]]

    def get_lowest(self, points):
        """
        Finds the point with the lowest y-coordinate.

        Parameters:
        - points: List of tuples (x, y) representing points

        Returns:
        - Tuple (x, y) representing the point with the lowest y-coordinate
        """
        return min(points, key=lambda x: x[1])


    def get_highest(self, points):
        """
        Finds the highest y-coordinate among the points.

        Parameters:
        - points: List of tuples (x, y) representing points

        Returns:
        - Float representing the highest y-coordinate
        """
        return max(points, key=lambda x: x[1])


    def get_bottom_width(self, calibration_scan, points_scan):
        """
        Returns the points in the calibration scan that correspond to the 
        bottom width of the conveyor based on the lowest point in the scan data.

        Parameters:
        - calibration_scan: List of tuples (x, y) representing calibration scan points
        - points_scan: List of tuples (x, y) representing scan points

        Returns:
        - List of tuples (x, y) representing points at the bottom width
        """
        lowest_point = self.get_lowest(points_scan)[1]
        return [point for point in calibration_scan if point[1] <= lowest_point]


    def find_material(self, args):
        """
        Processes the raw data from the scanner and returns the data that can be graphed.

        Parameters:
        - args: List containing [calibration_scan, points_scan, detection_type, RSSI_Threshold, window]

        Returns:
        - List of [graphing_set, conveyor_set, min_points, smoothed_top_scan]
        """
        calibration_scan, points_scan, detection_type, troughs_mthd_params, intensity_mthd_params, window_mthd_params, i_avg, i_std_dev, y_std_dev, material_offset = args
        conveyor_gap_threshold = 0.02
        distance_threshold = 0.02
        density_threshold = 0.8
        trim = 10
        
        try:
            top_scan = self.find_conveyor(points_scan, conveyor_gap_threshold)
            bottom_scan = calibration_scan
            top_positions = [point[:2] for point in top_scan]

            # NEW CODE --- Uses intensity filtering to find conveyor edges
            if detection_type == "intensity":
                
                RSSI_Threshold = i_avg + intensity_mthd_params['threshold_ratio'] * i_std_dev # Sets the intensity threshold for the "intensity" method of material detection
                smooth_window = intensity_mthd_params['smooth_window']
                min_segment_size = intensity_mthd_params['min_segment_size']


                filtered_intensities = savgol_filter([point[2] for point in top_scan], window_length=smooth_window, polyorder=2)
                filtered_intsity_set = [(top_scan[i][0], top_scan[i][1], filtered_intensities[i]) for i in range(len(top_scan))]

                material_set = []
                material_indices = []

                # Selects possible material points based on intensity threshold
                for i in range(len(filtered_intsity_set)):
                    if filtered_intsity_set[i][2] > RSSI_Threshold:
                        material_set.append(filtered_intsity_set[i][:2])
                        material_indices.append(i)

                if len(material_set) >= min_segment_size:
                    segments = []
                    segment_edge_indices = []

                    # Identify continuous segments in the material set
                    current_segment = [material_set[0]]
                    current_segment_start_index = material_indices[0]
                    for i in range(1, len(material_set)):
                        #Adds point to current segment if within distance threshold, otherwise starts a new segment
                        if material_set[i][0] - material_set[i - 1][0] <= distance_threshold:
                            current_segment.append(material_set[i])
                        else:
                            segments.append(current_segment)
                            current_segment_end_index = material_indices[i - 1]
                            segment_edge_indices.append((current_segment_start_index, current_segment_end_index))
                            current_segment_start_index = material_indices[i]
                            current_segment = [material_set[i]]
                    segments.append(current_segment)
                    segment_edge_indices.append((current_segment_start_index, material_indices[-1]))
                    
                    # Select only continuous scans of sufficient size
                    material_segments = []
                    material_edges = []
                    conveyor_set = []
                    for i in range(len(segments)):
                        segment = segments[i]
                        segment_index_width = segment_edge_indices[i][1] - segment_edge_indices[i][0] + 1
                        density = len(segment) / segment_index_width
                        if density > density_threshold and len(segment) >= min_segment_size:  #density threshold and minimum size

                            #Do a more precise edge search to include all points in the segment.                     
                            material_edges.append(self.material_edge_search(top_scan, segment_edge_indices[i], RSSI_Threshold))

                            #Define the top of the segment to be all points between the edges found.
                            # # OLD CODE --- Defines the top of the segment to be all points between the edges found. No offset applied.
                            # top = [top_positions[j] for j in range(material_edges[-1][0], material_edges[-1][1]+1)]
                            # NEW CODE --- Add material height offset to the top scan
                            top = [top_positions[j] + material_offset for j in range(material_edges[-1][0], material_edges[-1][1]+1)]
                            bottom = [point for point in bottom_scan if top[0][0] <= point[0] <= top[-1][0]]
                            material_segments.append(bottom[::-1] + top)

                            # Start building the conveyor set by removing the material segment from the top scan
                            if conveyor_set == []:
                                conveyor_set = top_positions[:material_edges[-1][0]] + bottom
                            else:
                                conveyor_set += top_positions[material_edges[-2][1]+1:material_edges[-1][0]] + bottom

                    # Finish building the conveyor set by adding any remaining points after the last material segment
                    if material_segments == []:
                        conveyor_set = top_positions
                        graphing_set = []
                        min_points = []
                    else:
                        #If the material exists, populate the conveyor set accordingly
                        conveyor_set += top_positions[material_edges[-1][1]+1:]
                        graphing_set = material_segments
                        min_points = [point for edge_pair in material_edges for point in [top_positions[edge_pair[0]], top_positions[edge_pair[1]]]]

                        
                    # Split the conveyor set into left and right sides based on the material edges
                    #left_conveyor = [point for point in conveyor_set if point[0] < top[0][0]]
                    #right_conveyor = [point for point in conveyor_set if point[0] > top[-1][0]]
                    #conveyor_set = left_conveyor + bottom + right_conveyor

                    #min_points = [top[0], top[-1]]
                    smoothed_top_scan = []
                else:
                    graphing_set = []
                    conveyor_set = top_positions
                    min_points = []
                    smoothed_top_scan = []

            elif detection_type == "troughs":
                # Uses a filtering method based on local minima to find conveyor edges
                trim  = troughs_mthd_params['trim']
                smooth_window = troughs_mthd_params['smooth_window']
                
                # Trim the edges of the top scan to remove noise
                top_scan = [(point[0], point[1]) for point in top_scan]
                top_scan_trimmed = top_scan[trim:-trim]
                # Use Savitzky-Golay filter to smooth the y-values of the top scan
                smoothed_top_vals = [savgol_filter(
                    [point[1] for point in top_scan_trimmed], 
                    window_length=smooth_window if smooth_window % 2 != 0 else smooth_window + 1, 
                    polyorder=2
                )]

                #Combine smoothed y values with original x values
                smoothed_top_scan = [(top_scan_trimmed[i][0], smoothed_top_vals[0][i]) for i in range(len(top_scan_trimmed))]

                # Find the indices of the first and last local minima
                list_of_mins = self.local_min(smoothed_top_scan)
                min_points = [point[1] for point in list_of_mins]
                if len(list_of_mins) >= 2:

                    #indices = [top_scan.index(list_of_mins[0]), top_scan.index(list_of_mins[-1])]
                    indices = list_of_mins[0][0], list_of_mins[-1][0]

                    # Restrict the top scan to the area between the two local minima
                    top = top_scan_trimmed[indices[0]:indices[1]]

                    # Filter bottom scan points to match the x-range of the top scan
                    bottom = [point for point in bottom_scan if top[0][0] <= point[0] <= top[-1][0]]

                    # Combine bottom and top scans to form the graphing set
                    graphing_set = bottom[::-1] + top
                    conveyor_set = top_scan[:indices[0]+trim] + bottom + top_scan[indices[1]+trim+1:]
                else:
                    graphing_set = []
                    conveyor_set = top_scan
                
                graphing_set = [graphing_set]

            elif detection_type == "window":
                # WINDOW-BASED DETECTION METHOD

                window_threshold = window_mthd_params['threshold_ratio'] * y_std_dev # Sets the position window for the "window" method of material detection
                edge_threshold = window_mthd_params['edge_threshold_ratio'] * y_std_dev # Sets the edge detection threshold
                smooth_window = window_mthd_params['smooth_window']
                min_segment_size = window_mthd_params['min_segment_size']
                
                # Use Savitzky-Golay filter to smooth the y-values of the top scan
                smoothed_top_vals = [savgol_filter(
                    [point[1] for point in top_scan],
                    window_length=smooth_window if smooth_window % 2 != 0 else smooth_window + 1,
                    polyorder=2
                )]
                smoothed_top_scan = [(top_scan[i][0], smoothed_top_vals[0][i]) for i in range(len(top_scan))]

                # Vectorized nearest-neighbor lookup: find closest bottom_scan point for each smoothed_top_scan point
                bottom_x = np.array([p[0] for p in bottom_scan])
                bottom_y = np.array([p[1] for p in bottom_scan])
                top_x_smooth = np.array([p[0] for p in smoothed_top_scan])
                top_y_smooth = np.array([p[1] for p in smoothed_top_scan])

                # bottom_scan is sorted by x (from find_conveyor), so use searchsorted
                sort_idx = np.argsort(bottom_x)
                bottom_x_sorted = bottom_x[sort_idx]
                bottom_y_sorted = bottom_y[sort_idx]

                indices = np.searchsorted(bottom_x_sorted, top_x_smooth, side='left')
                indices = np.clip(indices, 0, len(bottom_x_sorted) - 1)
                left_idx = np.clip(indices - 1, 0, len(bottom_x_sorted) - 1)
                nearest = np.where(
                    np.abs(bottom_x_sorted[left_idx] - top_x_smooth) < np.abs(bottom_x_sorted[indices] - top_x_smooth),
                    left_idx, indices
                )
                cal_y = bottom_y_sorted[nearest]

                # Vectorized threshold check
                diffs = top_y_smooth - cal_y
                above_threshold = diffs > window_threshold
                material_indices = np.where(above_threshold)[0].tolist()
                material_set = [smoothed_top_scan[i] for i in material_indices]

                # Builds segments of material to see if the material detected is continuous enough to be classed as material on the conveyor.
                
                if len(material_set) >= min_segment_size:
                    segments = []
                    segment_edge_indices = []

                    # Identify continuous segments in the material set
                    current_segment = [material_set[0]]
                    current_segment_start_index = material_indices[0]
                    for i in range(1, len(material_set)):
                        #Adds point to current segment if within distance threshold, otherwise starts a new segment
                        if material_set[i][0] - material_set[i - 1][0] <= distance_threshold:
                            current_segment.append(material_set[i])
                        else:
                            segments.append(current_segment)
                            current_segment_end_index = material_indices[i - 1]
                            segment_edge_indices.append((current_segment_start_index, current_segment_end_index))
                            current_segment_start_index = material_indices[i]
                            current_segment = [material_set[i]]
                    segments.append(current_segment)
                    segment_edge_indices.append((current_segment_start_index, material_indices[-1]))

                    # Select only continuous scans of sufficient size
                    material_segments = []
                    material_edges = []
                    conveyor_set = []
                    for i in range(len(segments)):
                        segment = segments[i]
                        segment_index_width = segment_edge_indices[i][1] - segment_edge_indices[i][0] + 1
                        density = len(segment) / segment_index_width
                        if density > density_threshold and len(segment) >= min_segment_size:  #density threshold and minimum size

                            #Do a more precise edge search to include all points in the segment.                     
                            material_edges.append(self.material_edge_search_window(top_scan, bottom_scan, segment_edge_indices[i], edge_threshold, material_offset))

                            #Define the top of the segment to be all points between the edges found.
                            # # OLD CODE --- Defines the top of the segment to be all points between the edges found. No offset applied.
                            # top = [top_positions[j] for j in range(material_edges[-1][0], material_edges[-1][1]+1)]
                            # NEW CODE --- Add material height offset to the top scan
                            top = [[top_positions[j][0], top_positions[j][1] + material_offset] for j in range(material_edges[-1][0], material_edges[-1][1]+1)]
                            bottom = [point for point in bottom_scan if top[0][0] <= point[0] <= top[-1][0]]
                            material_segments.append(bottom[::-1] + top)

                            # Start building the conveyor set by removing the material segment from the top scan
                            if conveyor_set == []:
                                conveyor_set = top_positions[:material_edges[-1][0]] + bottom
                            else:
                                conveyor_set += top_positions[material_edges[-2][1]+1:material_edges[-1][0]] + bottom

                    # Finish building the conveyor set by adding any remaining points after the last material segment
                    if material_segments == []:
                        conveyor_set = top_positions
                        graphing_set = []
                        min_points = []
                    else:
                        #If the material exists, populate the conveyor set accordingly
                        conveyor_set += top_positions[material_edges[-1][1]+1:]
                        graphing_set = material_segments
                        min_points = [point for edge_pair in material_edges for point in [top_positions[edge_pair[0]], top_positions[edge_pair[1]]]]

                    # Split the conveyor set into left and right sides based on the material edges
                    #left_conveyor = [point for point in conveyor_set if point[0] < top[0][0]]
                    #right_conveyor = [point for point in conveyor_set if point[0] > top[-1][0]]
                    #conveyor_set = left_conveyor + bottom + right_conveyor

                    #min_points = [top[0], top[-1]]
                else:
                    graphing_set = []
                    conveyor_set = top_positions
                    min_points = []
                    smoothed_top_scan = []
            else:
                pass
            
        except Exception as e:
            print(f"[Process_data] Error graphing_set: {e}, line: {sys.exc_info()[-1].tb_lineno}")
            graphing_set, conveyor_set, min_points, smoothed_top_scan = [], [], [], []

        return [graphing_set, conveyor_set, min_points, smoothed_top_scan]

    def local_min(self, points, compare_window=30, toggle_prominence=1, y_tolerance=0.005):
        """
        Finds local minima in a list of points within a compare window range.

        Parameters:
        - points: List of tuples (x, y) representing points
        - compare_window: Window size for moving average smoothing (default: 5).
        - toggle_prominence: If set to 1, checks for prominence of minima (default: 1)
        - prominence_ratio: Minimum ratio of points above minima to consider it prominent (default: 0.3)
        - y_tolerance: Maximum y-deviation within a trend to count as "flat" (default: 0.5)

        Returns:
        - List of tuples (x, y) representing substantial local minima points
        """
        window_length = compare_window * 2 + 1
        if len(points) < window_length:
            return []
        
        extrema = []

        # Step 1: Find candidate local minima (comparison with neighbors within a distance of the compare window)
        for i in range(compare_window, len(points) - compare_window):
            candidate = points[i]
            windowed_points = points[i - compare_window:i + compare_window + 1]

            # Check for local minima
            if (candidate[1] == min(windowed_points, key=lambda x: x[1])[1]):
                if extrema == [] or i - extrema[-1][0] > compare_window:  # Ensure minima are spaced apart
                    if toggle_prominence:
                        if candidate[1] + y_tolerance < max(windowed_points, key=lambda x: x[1])[1]:
                            extrema.append((i, candidate)) #stores index and point
                    else:
                        extrema.append((i, candidate)) #stores index and point
                    

        return extrema


    def find_conveyor(self, points, gap_threshold=0.02):
        """
        Identifies the core points of the conveyor from a list of points
        by finding the longest continuous run of closely-spaced points.

        Parameters:
        - points: List of tuples (x, y) or (x, y, i) representing points
        - gap_threshold: Maximum x-gap between consecutive points in a run

        Returns:
        - List of tuples representing the core conveyor points
        """
        if not points:
            return []

        # Find the point whose x is closest to 0.0
        mid_index = min(range(len(points)), key=lambda idx: abs(points[idx][0]))
        mid_point = points[mid_index]

        core_points = [mid_point]

        # Add points to the core from the front
        for point in points[mid_index + 1:]:
            if point[0] - core_points[-1][0] <= gap_threshold:
                core_points.append(point)
            else:
                break

        # Add points to the core from the back
        for point in reversed(points[:mid_index]):
            if core_points[0][0] - point[0] <= gap_threshold:
                core_points.insert(0, point)
            else:
                break

        return sorted(core_points, key=lambda point: point[0])


    def scan_width(self, points):
        """
        Calculates the width of the conveyor at the narrowest point.

        Parameters:
        - points: List of tuples (x, y) representing points

        Returns:
        - Float representing the narrowest width of the conveyor
        """
        extrema = self.local_extreme(points)
        if len(extrema) >= 2:
            return abs(extrema[0][0] - extrema[-1][0])
        return 0.0

    
    def antiunion(self, list1, list2):
        """
        Takes two lists and returns a new list with elements that are not common between the lists.

        Parameters:
        - list1: The first list
        - list2: The second list

        Returns:
        - A new list containing elements that are not common between list1 and list2
        """
        return list(set(list1) ^ set(list2))
    

    def calibrate_conveyor(self, calibration_sets):
        """
        Calibrates conveyor data by using edge sets to generate average left and right edges,
        trimming position sets, binning x positions, and calculating statistics.

        Parameters:
        - position_sets: List of lists containing position tuples (x, y) for each scan
        - edge_sets: List of pairs of edges (left_edge, right_edge) for each scan
        - intensity_sets: List of lists containing intensity values for each scan

        Returns:
        - calibration_positions: List of tuples (x, y) representing average calibrated positions
        - calibrated_edges: List of tuples representing the average left and right edge positions
        - intensity_points: List of all intensity values across all sets
        - calibrated_intensity: Average intensity value
        - intensity_std_dev: Standard deviation of intensity values
        """

        if not calibration_sets:
            return [], [], [], [], 0.0, 0.0

        # Skip any empty calibration scans (common during startup)
        calibration_sets = [cal_set for cal_set in calibration_sets if cal_set]
        if not calibration_sets:
            return [], [], [], [], 0.0, 0.0
        
        edge_sets = []
        for calibration_set in calibration_sets:
            edge_pair = [calibration_set[0], calibration_set[-1]]
            edge_sets.append(edge_pair)
        
        # Step 1: Generate average left and right edge positions from edge_sets
        left_edges = [edge_pair[0] for edge_pair in edge_sets]
        right_edges = [edge_pair[1] for edge_pair in edge_sets]
        
        avg_left_x = sum(edge[0] for edge in left_edges) / len(left_edges)
        avg_left_y = sum(edge[1] for edge in left_edges) / len(left_edges)
        avg_left_edge = (avg_left_x, avg_left_y)
        
        avg_right_x = sum(edge[0] for edge in right_edges) / len(right_edges)
        avg_right_y = sum(edge[1] for edge in right_edges) / len(right_edges)
        avg_right_edge = (avg_right_x, avg_right_y)
        
        # Step 2: Trim position sets to be within left and right edges
        trimmed_calibration_sets = []
        for calibration_set in calibration_sets:
            # Trim based on x-coordinate boundaries between left and right edges
            trimmed_set = [pos for pos in calibration_set if avg_left_x <= pos[0] <= avg_right_x]
            trimmed_calibration_sets.append(trimmed_set)
        
        # Step 3: Collect x positions into bins based on closest x point in first set
        
        first_set_x_points = sorted([pos[0] for pos in trimmed_calibration_sets[0]])
        binned_points = {x: [] for x in first_set_x_points}
        
        # Bin all positions from other sets to the closest x point in the first set
        for calibration_set in trimmed_calibration_sets:
            for point in calibration_set:
                # Find the closest x point in the first set
                closest_x = min(first_set_x_points, key=lambda fx: abs(fx - point[0]))
                binned_points[closest_x].append(point)
        
        # Step 4: Calculate average and standard deviation from binned y positions
        bin_y_averages = {}
        bin_i_averages = {}
        bin_std_devs = {}
        
        for bin_x in sorted(binned_points.keys()):
            if binned_points[bin_x]:
                y_positions = [pos[1] for pos in binned_points[bin_x]]
                intensities = [pos[2] for pos in binned_points[bin_x]]
                avg_y = sum(y_positions) / len(y_positions)
                avg_i = sum(intensities) / len(intensities)
                variance = sum((p - avg_y) ** 2 for p in y_positions) / len(y_positions)
                std_dev = math.sqrt(variance)
                bin_y_averages[bin_x] = avg_y
                bin_i_averages[bin_x] = avg_i
                bin_std_devs[bin_x] = std_dev
        
        # Reconstruct calibration positions using x points from the first set and averaged y values
        calibration_points = []
        calibration_std_devs = []
        intensity_set = []
        for bin_x in first_set_x_points:
            if bin_x in bin_y_averages:
                calibration_points.append((bin_x, bin_y_averages[bin_x]))
                intensity_set.append((bin_x, bin_i_averages[bin_x]))
                calibration_std_devs.append(bin_std_devs[bin_x])

        
        # Step 5: Get average intensity and standard deviation from all intensity points
        intensity_points = []
        for calibration_set in calibration_sets:
            for point in calibration_set:
                intensity_points.append(point[2])
        
        calibrated_intensity = sum(intensity_points) / len(intensity_points)
        variance = sum((i - calibrated_intensity) ** 2 for i in intensity_points) / len(intensity_points)
        intensity_std_dev = math.sqrt(variance)
        
        # Use the average left and right edges as calibrated edges
        calibrated_edges = [avg_left_edge, avg_right_edge]
        
        return calibration_points, calibrated_edges, calibration_std_devs, intensity_set, calibrated_intensity, intensity_std_dev
    
    def calibration_instance(self, x_points, y_points, i_points, conveyor_gap_threshold = 0.02):
        """
        Retrieves and calibrates the conveyor points based on the stored x and y coordinates.

        Returns:
        list: A list of tuples representing the calibrated conveyor points, where each tuple is (y, x).
        """
        points = []
        
        # Check if both x and y coordinate lists have elements
        if len(x_points) > 0 and len(y_points) > 0:
            # Pair x and y coordinates and add them to the points list
            for x, y, i in zip(x_points, y_points, i_points):
                points.append((y, x, i))

        calibration_points = self.find_conveyor(points, conveyor_gap_threshold)
        
        return calibration_points

    def calibrate_idler_geometry(self, left_corner_pos, right_corner_pos, angle_deg, idler_depth):
        
        angle_rad = math.radians(angle_deg)
        angle_tan = math.tan(angle_rad)
        angle_cos = math.cos(angle_rad)

        # unpack postion from left and right corner
        x1, y1 = left_corner_pos
        x2, y2 = right_corner_pos

        # Calculate intersection points between idler surface virtual extentions
        middle_y = y1 - idler_depth

        intersect_x1 = x1 + (idler_depth / math.tan(angle_rad))
        intersect_x2 = x2 - (idler_depth / math.tan(angle_rad))

        return intersect_x1, intersect_x2, middle_y, angle_tan, angle_cos
        
    
    def calculate_idler_pos(self, top_scan, left_corner_pos, right_corner_pos, angle_tan, intersect_x1, intersect_x2, middle_y):
        """
        Calculates the position of the lower idler manifolds based on the corner positions, angle, and offset.
        it then uses this to calculate the belt position.
        Parameters:
        top_scan (list of tuples): A list of (x, y) tuples representing the top scan points.
        left_corner_pos (tuple): The (x, y) coordinates of the left corner.
        right_corner_pos (tuple): The (x, y) coordinates of the right corner.
        angle_deg (float): The angle of declination in degrees.
        idler_depth (float): The offset distance for the idlers.

        Returns:
        list of tuples: A list of (x, y) tuples representing the idler points.
        """
        idler_points = []

        # unpack postion from left and right corner
        x1, y1 = left_corner_pos
        x2, y2 = right_corner_pos

        for point in top_scan:
            x = point[0]
            if x >= x1 and x <= intersect_x1:
                # Left side idler
                y = y1 - (x - x1) * angle_tan
                idler_points.append((x, y))
            elif x > intersect_x1 and x < intersect_x2:
                # Middle idler
                y = middle_y
                idler_points.append((x, y))
            elif x >= intersect_x2 and x <= x2:
                # Right side idler
                y = y2 - (x2 - x) * angle_tan
                idler_points.append((x, y))

        return idler_points
    
    def calculate_expected_belt_points(self, material_scan, material_edge_indices, idler_points, belt_thickness, intersect_x1, intersect_x2, angle_cos):
        """
        Calculates the hidden belt points based on the idler points and belt thickness.

        Parameters:
        idler_points (list of tuples): A list of (x, y) tuples representing the idler points.
        belt_thickness (float): The thickness of the belt.

        Returns:
        list of tuples: A list of (x, y) tuples representing the hidden belt points.
        """
        hidden_belt_points = []

        # refines the range of idler points considered to only those under the material.
        hidden_idler_points = idler_points[material_edge_indices[0]:material_edge_indices[1]]

        # Raises each point by the belt thickness.
        for point in material_scan:
            x, y = point
            if x <= intersect_x1:
                hidden_y = y + belt_thickness * angle_cos
                hidden_belt_points.append((x, hidden_y))

        

        return hidden_belt_points
    
    def material_edge_search(self, top_scan, segment_edge_indices, RSSI_Threshold):
        """
        A precise search to look for edges of material close to the edge indices.
        """
        Search = segment_edge_indices[0]
        material_front_edge = []
        if top_scan[Search][2] < RSSI_Threshold:
            Search += 1
            while material_front_edge == [] and Search < len(top_scan) - 1:
                if top_scan[Search][2] < RSSI_Threshold:
                    Search += 1
                else:
                    material_front_edge = Search - 1
        else:
            Search -= 1
            while material_front_edge == [] and Search > 0:
                if top_scan[Search][2] >= RSSI_Threshold:
                    Search -= 1
                else:
                    material_front_edge = Search + 1
            if Search == 0 and top_scan[Search][2] >= RSSI_Threshold:
                material_front_edge = 0

        Search = segment_edge_indices[1]
        material_back_edge = []
        if top_scan[Search][2] < RSSI_Threshold:
            Search -= 1
            while material_back_edge == [] and Search > 0:
                if top_scan[Search][2] < RSSI_Threshold:
                    Search -= 1
                else:
                    material_back_edge = Search + 1
        else:
            Search += 1
            while material_back_edge == [] and Search < len(top_scan) - 1:
                if top_scan[Search][2] >= RSSI_Threshold:
                    Search += 1
                else:
                    material_back_edge = Search - 1
            if Search == len(top_scan) - 1 and top_scan[Search][2] >= RSSI_Threshold:
                material_back_edge = len(top_scan) - 1

        # Fallback: if no edge found, use the original segment edges
        if material_front_edge == []:
            material_front_edge = segment_edge_indices[0]
        if material_back_edge == []:
            material_back_edge = segment_edge_indices[1]

        return (material_front_edge, material_back_edge)

    def material_edge_search_window(self, top_scan, bottom_scan, segment_edge_indices, edge_window, material_offset):
        """
        A precise search to look for edges of material close to the edge indices.
        """
        Search = segment_edge_indices[0]
        cal_search_value = min(bottom_scan, key=lambda x: abs(x[0] - top_scan[Search][0]))
        cal_search = bottom_scan.index(cal_search_value)

        material_front_edge = []
        
        # Checks the front edge of the material segment moving backwards until a conveyor point is found.
        while material_front_edge == [] and Search > 0:
            if top_scan[Search][1] + material_offset - bottom_scan[cal_search][1] >= edge_window:
                Search -= 1
                if abs(top_scan[Search][0] - bottom_scan[cal_search - 1][0]) < abs(top_scan[Search][0] - bottom_scan[cal_search][0]):
                    cal_search -= 1
            else:
                material_front_edge = Search + 1
        
        # Checks the back edge of the material by moving forward until a conveyor point is found.
        Search = segment_edge_indices[1]
        material_back_edge = []
        while material_back_edge == [] and Search < len(top_scan) - 1:
            if top_scan[Search][1] + material_offset - bottom_scan[cal_search][1] >= edge_window:
                Search += 1
                if abs(top_scan[Search][0] - bottom_scan[cal_search + 1][0]) < abs(top_scan[Search][0] - bottom_scan[cal_search][0]):
                    cal_search += 1
            else:
                material_back_edge = Search - 1

        # Fallback: if no edge found, use the original segment edges
        if material_front_edge == []:
            material_front_edge = segment_edge_indices[0]
        if material_back_edge == []:
            material_back_edge = segment_edge_indices[1]

        return (material_front_edge, material_back_edge)




