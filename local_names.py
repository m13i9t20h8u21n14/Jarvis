import xml.etree.ElementTree as ET
import csv
import math

try:
    import pandas as pd
    has_pandas = True
except ImportError:
    has_pandas = False

def haversine(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = math.sin(delta_phi/2.0)**2 + math.cos(phi1)*math.cos(phi2) * math.sin(delta_lambda/2.0)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))

    return R * c

print("Parsing tumkur.osm for places...")
tree = ET.parse('tumkur.osm')
root = tree.getroot()

nodes = {}
for node in root.findall('node'):
    nid = node.get('id')
    lat = float(node.get('lat'))
    lon = float(node.get('lon'))
    nodes[nid] = (lat, lon)

places = []

# Check nodes for places
for node in root.findall('node'):
    tags = {tag.get('k'): tag.get('v') for tag in node.findall('tag')}
    # Often points of interest (amenity, leisure, shop) have names too, we can use them as area references!
    if 'name' in tags:
        is_place = 'place' in tags or 'amenity' in tags or 'landuse' in tags
        if is_place:
            lat = float(node.get('lat'))
            lon = float(node.get('lon'))
            places.append({'name': tags['name'], 'lat': lat, 'lon': lon})

# Check ways for places
for way in root.findall('way'):
    tags = {tag.get('k'): tag.get('v') for tag in way.findall('tag')}
    if 'name' in tags:
        is_place = 'place' in tags or 'amenity' in tags or 'landuse' in tags or 'leisure' in tags
        if is_place:
            nd_elements = way.findall('nd')
            lats = []
            lons = []
            for nd in nd_elements:
                ref = nd.get('ref')
                if ref in nodes:
                    lats.append(nodes[ref][0])
                    lons.append(nodes[ref][1])
            if lats:
                center_lat = sum(lats) / len(lats)
                center_lon = sum(lons) / len(lons)
                places.append({'name': tags['name'], 'lat': center_lat, 'lon': center_lon})

print(f"Found {len(places)} named places/POIs in the map.")

csv_file = 'tumakuru_road_risk_scores.csv' # read from original
out_csv_file = 'tumakuru_road_risk_scores_named.csv'
out_excel_file = 'tumakuru_road_risk_scores_named.xlsx'

rows = []
with open(csv_file, 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    for row in reader:
        rows.append(row)

updated_count = 0
for row in rows:
    if row['Road/Area Name'] == 'Unnamed Road' or row['Road/Area Name'] == 'Unknown Area':
        lat = float(row['Latitude'])
        lon = float(row['Longitude'])
        
        if places:
            closest_place = min(places, key=lambda p: haversine(lat, lon, p['lat'], p['lon']))
            dist = haversine(lat, lon, closest_place['lat'], closest_place['lon'])
            if dist < 2000: # within 2km
                row['Road/Area Name'] = f"Area near {closest_place['name']}"
                updated_count += 1
            else:
                row['Road/Area Name'] = 'Unnamed Road (Tumakuru)'
        else:
            row['Road/Area Name'] = 'Unnamed Road (Tumakuru)'

with open(out_csv_file, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        writer.writerow(row)

print(f"Updated {updated_count} unnamed roads using local GIS data.")

if has_pandas:
    try:
        df = pd.read_csv(out_csv_file)
        df.to_excel(out_excel_file, index=False)
        print(f"Saved updated names to Excel: {out_excel_file}")
    except Exception as e:
        print(f"Error creating Excel: {e}")
