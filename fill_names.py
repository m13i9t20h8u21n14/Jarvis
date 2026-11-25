import csv
import json
import time
import urllib.request
import urllib.error

try:
    import pandas as pd
    has_pandas = True
except ImportError:
    has_pandas = False

csv_file = 'tumakuru_road_risk_scores.csv'
out_csv_file = 'tumakuru_road_risk_scores_named.csv'
out_excel_file = 'tumakuru_road_risk_scores_named.xlsx'

rows = []
with open(csv_file, 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    for row in reader:
        rows.append(row)

unnamed_count = sum(1 for row in rows if row['Road/Area Name'] == 'Unnamed Road')
print(f"Found {unnamed_count} unnamed roads out of {len(rows)} total.")

def reverse_geocode(lat, lon):
    url = f"https://nominatim.openstreetmap.org/reverse?format=json&lat={lat}&lon={lon}&zoom=18&addressdetails=1"
    req = urllib.request.Request(url, headers={'User-Agent': 'AntigravityGISAgent/1.0 (mithun@example.com)'})
    try:
        with urllib.request.urlopen(req) as response:
            data = json.loads(response.read().decode())
            address = data.get('address', {})
            
            # Try to get the most specific area/road name possible
            name_parts = []
            if 'road' in address:
                name_parts.append(address['road'])
            if 'neighbourhood' in address:
                name_parts.append(address['neighbourhood'])
            if 'suburb' in address:
                name_parts.append(address['suburb'])
            if 'village' in address:
                name_parts.append(address['village'])
            if 'city_district' in address:
                name_parts.append(address['city_district'])
                
            if name_parts:
                return ", ".join(name_parts[:2]) # return top 2 specific locators
            return None
    except Exception as e:
        print(f"Geocoding error for {lat},{lon}: {e}")
        return None

processed = 0
for row in rows:
    if row['Road/Area Name'] == 'Unnamed Road':
        lat = row['Latitude']
        lon = row['Longitude']
        name = reverse_geocode(lat, lon)
        if name:
            row['Road/Area Name'] = name
        else:
            row['Road/Area Name'] = 'Unknown Area'
        processed += 1
        print(f"[{processed}/{unnamed_count}] Updated to: {row['Road/Area Name']}")
        time.sleep(1.1) # Respect Nominatim usage policy

with open(out_csv_file, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        writer.writerow(row)

print(f"Saved updated names to {out_csv_file}")

if has_pandas:
    try:
        df = pd.read_csv(out_csv_file)
        df.to_excel(out_excel_file, index=False)
        print(f"Saved updated names to Excel: {out_excel_file}")
    except Exception as e:
        print(f"Error creating Excel: {e}")

