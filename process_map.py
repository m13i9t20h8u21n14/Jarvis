import xml.etree.ElementTree as ET
import csv
import math

try:
    import pandas as pd
    has_pandas = True
except ImportError:
    has_pandas = False

def get_risk_score(tags):
    # Base score by highway type
    hw = tags.get('highway', '')
    
    base_scores = {
        'motorway': 80,
        'trunk': 80,
        'motorway_link': 80,
        'trunk_link': 80,
        'primary': 75,
        'primary_link': 75,
        'secondary': 65,
        'secondary_link': 65,
        'tertiary': 55,
        'tertiary_link': 55,
        'unclassified': 45,
        'residential': 40,
        'living_street': 30,
        'pedestrian': 15,
        'footway': 15,
        'path': 20,
        'track': 30,
        'cycleway': 25,
        'steps': 35
    }
    
    score = base_scores.get(hw, 50) # default 50
    reasons = [f"highway={hw}"]
    
    # Adjustments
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
        elif foot == 'yes' or foot == 'designated':
            score -= 10
            reasons.append(f"foot={foot}")

    if 'crossing' in tags:
        score -= 5
        reasons.append(f"crossing={tags['crossing']}")
        
    # Clamp between 0 and 100
    score = max(0, min(100, score))
    return score, ", ".join(reasons)

def get_risk_range(score):
    if score <= 20:
        return "Very Low Risk"
    elif score <= 40:
        return "Low Risk"
    elif score <= 60:
        return "Moderate Risk"
    elif score <= 80:
        return "High Risk"
    else:
        return "Very High Risk"

print("Parsing tumkur.osm...")
tree = ET.parse('tumkur.osm')
root = tree.getroot()

nodes = {}
for node in root.findall('node'):
    nid = node.get('id')
    lat = float(node.get('lat'))
    lon = float(node.get('lon'))
    nodes[nid] = (lat, lon)

results = []
print(f"Loaded {len(nodes)} nodes.")

for way in root.findall('way'):
    tags = {}
    for tag in way.findall('tag'):
        tags[tag.get('k')] = tag.get('v')
        
    if 'highway' in tags:
        way_id = way.get('id')
        name = tags.get('name', 'Unnamed Road')
        
        # Calculate center coordinates
        nd_elements = way.findall('nd')
        lats = []
        lons = []
        for nd in nd_elements:
            ref = nd.get('ref')
            if ref in nodes:
                lats.append(nodes[ref][0])
                lons.append(nodes[ref][1])
                
        if not lats:
            continue
            
        center_lat = sum(lats) / len(lats)
        center_lon = sum(lons) / len(lons)
        
        score, reason = get_risk_score(tags)
        risk_range = get_risk_range(score)
        
        results.append({
            'Area/Road Segment ID': way_id,
            'Road/Area Name': name,
            'Latitude': center_lat,
            'Longitude': center_lon,
            'Risk Score (0–100)': score,
            'Risk Range': risk_range,
            'Reason/Available GIS Factors': reason + " (Initial/estimated GIS risk score)"
        })

csv_file = 'tumakuru_road_risk_scores.csv'
fields = ['Area/Road Segment ID', 'Road/Area Name', 'Latitude', 'Longitude', 'Risk Score (0–100)', 'Risk Range', 'Reason/Available GIS Factors']

print(f"Processed {len(results)} road segments.")

with open(csv_file, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    for row in results:
        writer.writerow(row)

print(f"Created {csv_file}")

try:
    if has_pandas:
        df = pd.read_csv(csv_file)
        df.to_excel('tumakuru_road_risk_scores.xlsx', index=False)
        print("Created Excel file using pandas.")
    else:
        print("pandas not available, falling back to basic Excel output...")
        # A simple hack to create an Excel file if pandas/openpyxl is not available is 
        # not practically easy from scratch in python without standard zipfile + xml writing.
        # So we leave it as CSV and report it.
except Exception as e:
    print(f"Error creating Excel file: {e}")
