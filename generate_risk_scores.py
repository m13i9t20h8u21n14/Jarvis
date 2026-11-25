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

def get_risk_score(tags):
    hw = tags.get('highway', '')
    base_scores = {
        'motorway': 80, 'trunk': 80, 'motorway_link': 80, 'trunk_link': 80,
        'primary': 75, 'primary_link': 75, 'secondary': 65, 'secondary_link': 65,
        'tertiary': 55, 'tertiary_link': 55, 'unclassified': 45, 'residential': 40,
        'living_street': 30, 'pedestrian': 15, 'footway': 15, 'path': 20,
        'track': 30, 'cycleway': 25, 'steps': 35
    }
    score = base_scores.get(hw, 50)
    reasons = [f"highway={hw}"]
    
    if 'sidewalk' in tags:
        sw = tags['sidewalk']
        if sw in ('yes', 'both', 'left', 'right'):
            score -= 15
            reasons.append(f"sidewalk={sw}")
        elif sw == 'no':
            score += 10
            reasons.append("sidewalk=no")
            
    if 'lit' in tags:
        lit = tags['lit']
        if lit == 'yes':
            score -= 5
            reasons.append("lit=yes")
        elif lit == 'no':
            score += 5
            reasons.append("lit=no")
            
    if 'surface' in tags:
        surf = tags['surface']
        if surf in ('paved', 'asphalt', 'concrete', 'paving_stones'):
            score -= 5
            reasons.append(f"surface={surf}")
        elif surf in ('unpaved', 'dirt', 'gravel', 'sand'):
            score += 10
            reasons.append(f"surface={surf}")
            
    if 'foot' in tags:
        foot = tags['foot']
        if foot == 'no':
            score += 20
            reasons.append("foot=no")
        elif foot in ('yes', 'designated'):
            score -= 10
            reasons.append(f"foot={foot}")

    if 'crossing' in tags:
        score -= 5
        reasons.append(f"crossing={tags['crossing']}")
        
    score = max(0, min(100, score))
    return score, ", ".join(reasons)

def get_risk_range(score):
    if score <= 20: return "Very Low Risk"
    elif score <= 40: return "Low Risk"
    elif score <= 60: return "Moderate Risk"
    elif score <= 80: return "High Risk"
    else: return "Very High Risk"

print("Parsing tumkur.osm...")
tree = ET.parse('tumkur.osm')
root = tree.getroot()

nodes = {}
for node in root.findall('node'):
    nid = node.get('id')
    nodes[nid] = (float(node.get('lat')), float(node.get('lon')))

places = []
for node in root.findall('node'):
    tags = {tag.get('k'): tag.get('v') for tag in node.findall('tag')}
    if 'name' in tags and ('place' in tags or 'amenity' in tags or 'landuse' in tags):
        places.append({'name': tags['name'], 'lat': float(node.get('lat')), 'lon': float(node.get('lon'))})

for way in root.findall('way'):
    tags = {tag.get('k'): tag.get('v') for tag in way.findall('tag')}
    if 'name' in tags and ('place' in tags or 'amenity' in tags or 'landuse' in tags or 'leisure' in tags):
        lats, lons = [], []
        for nd in way.findall('nd'):
            ref = nd.get('ref')
            if ref in nodes:
                lats.append(nodes[ref][0])
                lons.append(nodes[ref][1])
        if lats:
            places.append({'name': tags['name'], 'lat': sum(lats)/len(lats), 'lon': sum(lons)/len(lons)})

results = []
for way in root.findall('way'):
    tags = {tag.get('k'): tag.get('v') for tag in way.findall('tag')}
    if 'highway' in tags:
        way_id = way.get('id')
        name = tags.get('name', '')
        
        lats, lons = [], []
        for nd in way.findall('nd'):
            ref = nd.get('ref')
            if ref in nodes:
                lats.append(nodes[ref][0])
                lons.append(nodes[ref][1])
                
        if not lats: continue
        
        center_lat = sum(lats) / len(lats)
        center_lon = sum(lons) / len(lons)
        
        if not name or name == 'Unnamed Road':
            if places:
                closest = min(places, key=lambda p: haversine(center_lat, center_lon, p['lat'], p['lon']))
                dist = haversine(center_lat, center_lon, closest['lat'], closest['lon'])
                name = f"Area near {closest['name']}" if dist < 2000 else 'Unnamed Road (Tumakuru)'
            else:
                name = 'Unnamed Road (Tumakuru)'
                
        score, reason = get_risk_score(tags)
        
        results.append({
            'Area/Road Segment ID': way_id,
            'Road/Area Name': name,
            'Latitude': center_lat,
            'Longitude': center_lon,
            'Risk Score (0–100)': score,
            'Risk Range': get_risk_range(score),
            'Reason/Available GIS Factors': reason + " (Initial/estimated GIS risk score)"
        })

csv_file = 'tumakuru_road_risk_scores.csv'
fields = ['Area/Road Segment ID', 'Road/Area Name', 'Latitude', 'Longitude', 'Risk Score (0–100)', 'Risk Range', 'Reason/Available GIS Factors']

with open(csv_file, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(results)

if has_pandas:
    pd.read_csv(csv_file).to_excel('tumakuru_road_risk_scores.xlsx', index=False)
    print("Successfully created combined single Excel file!")
