"""
This module provides functions for calculating various metrics related to the cross-section of a conveyor belt,
such as the area of the cross-section, the center of gravity (CoG), belt misalignment, and the maximum height.
"""

from analysis.process_data import ProcessData

class Calculations:
    def __init__(self):
        """
        Initializes the Calculations class, setting up instances for processing data and generating fake data.
        """
        self.process_data = ProcessData()

    def polygon_area(self, material_points):
        """
        Calculates the area of the polygon formed by the points in the graphing set.

        Parameters:
        graphing_set (list of tuples): A list of (x, y) tuples representing the vertices of the polygon.

        Returns:
        float: The area of the polygon.
        """
        total_area = 0.0
        
        for graphing_set in material_points:
            n = len(graphing_set)
            area = 0.0
            
            # Loop through each pair of adjacent points
            for i in range(n):
                x1, y1 = graphing_set[i]
                x2, y2 = graphing_set[(i + 1) % n]  # Wrap around to the first point
                area += (x1 * y2) - (y1 * x2)

            #Convert the area into square centimeters from square meters
            area *= 10000
            # Accumulate the area of each polygon
            total_area += abs(area) / 2.00

        return total_area

    def get_CoG(self, material_points):
        """
        Calculates the centroid (center of gravity) of the polygon formed by the points in the graphing set.

        Parameters:
        graphing_set (list of tuples): A list of (x, y) or (x, y, i) tuples representing the vertices of the polygon.

        Returns:
        tuple: The (x, y) coordinates of the centroid, or (0, 0) if insufficient points.
        """
        graphing_set = [point for segment in material_points for point in segment]

        if len(graphing_set) < 3:
            return (0, 0)

        # Work on a copy to avoid mutating the input; use [:2] for 3-tuple compatibility
        pts = list(graphing_set)
        n = len(pts)

        # Ensure the polygon is closed
        if pts[0][:2] != pts[-1][:2]:
            pts.append(pts[0])

        # Calculate the signed area of the polygon
        A = 0
        for i in range(n - 1):
            x0, y0 = pts[i][:2]
            x1, y1 = pts[i + 1][:2]
            A += x0 * y1 - x1 * y0
        A *= 0.5

        # Guard zero area
        if abs(A) < 1e-10:
            return (0, 0)

        # Calculate the centroid coordinates
        Cx = 0
        Cy = 0
        for i in range(n - 1):
            x0, y0 = pts[i][:2]
            x1, y1 = pts[i + 1][:2]
            factor = (x0 * y1 - x1 * y0)
            Cx += (x0 + x1) * factor
            Cy += (y0 + y1) * factor
        Cx /= (6 * A)
        Cy /= (6 * A)

        return Cx, Cy

    def scan_alert(self, left_point, right_point, calibrated_edges):
        """
        Determines if the conveyor is misaligned based on the scan points and the calibrated edges.

        Parameters:
        left_point (tuple): The (x, y) coordinates of the left scan point.
        right_point (tuple): The (x, y) coordinates of the right scan point.
        calibrated_edges (list of tuples): The (x, y) coordinates of the calibrated edges.

        Returns:
        str: A warning or fault message if the conveyor is misaligned, or a blank string if aligned.
        """
        scan_points = [left_point, right_point]

        # Compare each scan point with the corresponding calibrated edge
        for scan, calibration in zip(scan_points, calibrated_edges):
            distance_x = scan[0] - calibration[0]
            distance_y = scan[1] - calibration[1]
        
            if abs(distance_x) <= 0.05 and abs(distance_y) <= 0.05:
                continue  # No significant misalignment, continue checking the next point pair

            if 0.05 < abs(distance_x) <= 0.08 or 0.05 < abs(distance_y) <= 0.08:
                if distance_x < -0.05 or distance_y < -0.05:
                    return "Warning: Conveyor Misaligned Right"  # Moving a little to the right
                elif distance_x > 0.05 or distance_y > 0.05:
                    return "Warning: Conveyor Misaligned Left"  # Moving a little to the left

            if abs(distance_x) > 0.08 or abs(distance_y) > 0.08:
                if distance_x < -0.08 or distance_y < -0.08:
                    return "Fault: Conveyor Misaligned Right"  # Moved significantly to the right
                elif distance_x > 0.08 or distance_y > 0.08:
                    return "Fault: Conveyor Misaligned Left"  # Moved significantly to the left

        return " "  # Conveyor is aligned

    def get_max_height(self, material_points, Global_minimum):
        """
        Determines the maximum height of the cargo on the conveyor belt by finding the difference between 
        the highest point and the lowest point in the graphing set.

        Parameters:
        graphing_set (list of tuples): A list of (x, y) tuples representing the points in the graphing set.

        Returns:
        float: The maximum height of the cargo.
        """
        graphing_set = [point for segment in material_points for point in segment]

        highest_point = self.process_data.get_highest(graphing_set)

        #Calculates the max height in centimeters
        max_height = 100*(highest_point[1] - Global_minimum)
        
        return max_height, highest_point
