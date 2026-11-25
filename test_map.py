import osmnx as ox
try:
    print("Loading tumkur.osm...")
    graph = ox.graph_from_xml('tumkur.osm', simplify=True)
    print(f"Graph loaded. Nodes: {len(graph.nodes)}, Edges: {len(graph.edges)}")
    
    # Get bounds
    if len(graph.nodes) > 0:
        lats = [data['y'] for node, data in graph.nodes(data=True)]
        lons = [data['x'] for node, data in graph.nodes(data=True)]
        
        print(f"Lat bounds: {min(lats)} to {max(lats)}")
        print(f"Lon bounds: {min(lons)} to {max(lons)}")
        
        # Test nearest node
        node = ox.distance.nearest_nodes(graph, 77.1084, 13.3323)
        print(f"Nearest node to mock station: {node}")
    else:
        print("Graph has no nodes!")
except Exception as e:
    print(f"Error: {e}")
