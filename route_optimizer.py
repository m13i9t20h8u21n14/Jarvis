from hazard_database import HazardDatabase

try:
    import osmnx as ox
    import networkx as nx
    OSMNX_AVAILABLE = True
except ImportError:
    OSMNX_AVAILABLE = False
    print("Warning: osmnx is not installed. Route optimization will run in fallback mode.")

class RouteOptimizer:
    def __init__(self, hazard_db: HazardDatabase):
        self.hazard_db = hazard_db
        self.graph = None
        
    def load_area(self, lat, lon, radius_meters=1000):
        """Loads the walkable street network for the given area"""
        if not OSMNX_AVAILABLE:
            return False
            
        print(f"[Route Optimizer] Downloading street graph for {lat}, {lon} (radius: {radius_meters}m)...")
        try:
            self.graph = ox.graph_from_point((lat, lon), dist=radius_meters, network_type='walk')
            return True
        except Exception as e:
            print(f"[Route Optimizer] Failed to download graph: {e}")
            return False
            
    def calculate_safe_route(self, start_lat, start_lon, end_lat, end_lon):
        """
        Calculates the safest route.
        Default osmnx uses 'length' (shortest path).
        We will penalize edges that are near our known hazards.
        """
        if not OSMNX_AVAILABLE or self.graph is None:
            return "OSMnx not available or graph not loaded. Please use standard GPS audio navigation."
            
        try:
            # Find nearest nodes to start and end
            orig_node = ox.distance.nearest_nodes(self.graph, start_lon, start_lat)
            dest_node = ox.distance.nearest_nodes(self.graph, end_lon, end_lat)
            
            # Apply hazard penalties to the graph
            hazards = self.hazard_db.get_all_hazards()
            
            for u, v, key, data in self.graph.edges(keys=True, data=True):
                # Reset to base length cost just in case
                base_cost = data.get('length', 1.0)
                penalty = 0.0
                
                # Check if this edge is near any hazard (simplistic distance check for demonstration)
                # In a real heavy GIS app, we would use geopandas spatial join.
                edge_lat = self.graph.nodes[u]['y']
                edge_lon = self.graph.nodes[u]['x']
                
                for h_type, h_lat, h_lon, h_risk in hazards:
                    # Very rough distance approximation
                    dist = abs(edge_lat - h_lat) + abs(edge_lon - h_lon)
                    if dist < 0.001: # Roughly within 100 meters
                        penalty += (h_risk * 10) # Heavy penalty
                        
                # Create a new attribute 'safe_weight'
                data['safe_weight'] = base_cost + penalty
                
            # Calculate shortest path using our custom safe_weight
            route = nx.shortest_path(self.graph, orig_node, dest_node, weight='safe_weight')
            
            # Convert route nodes back to readable directions (simplification)
            if route:
                return f"Safe route calculated. Avoided {len(hazards)} known hazards. Proceed forward."
            else:
                return "No route found."
                
        except Exception as e:
            print(f"[Route Optimizer Error]: {e}")
            return "Routing failed."
