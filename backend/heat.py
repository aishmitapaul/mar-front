import pandas as pd
import folium
from folium.plugins import HeatMap, TimestampedGeoJson
from sklearn.preprocessing import MinMaxScaler
import os

def generate_heatmap(region, year):
    # Load dataset
    df = pd.read_csv("indian_ocean_latlon_pollution_heatmap_dataset.csv")

    # Region configuration
    region_center = {
        "Indian Ocean": ([0, 75], 3),
        "Bay of Bengal": ([15, 90], 5),
        "Arabian Sea": ([15, 60], 5)
    }

    if region not in region_center:
        raise ValueError("Invalid region")

    center, zoom = region_center[region]

    # Filter by region and year
    region_df = df[(df["Region"] == region) & (df["Year"] == year)].copy()

    pollution_cols = [
        "Oil_Area_km2",
        "Oil_Volume_m3",
        "Plastic_Density_items_per_km2",
        "Persistence_days",
        "Frequency_events_per_year"
    ]

    # Normalize features
    scaler = MinMaxScaler()
    region_df[pollution_cols] = scaler.fit_transform(region_df[pollution_cols])

    # Severity index
    region_df["Severity_Index"] = (
        0.30 * region_df["Oil_Area_km2"] +
        0.25 * region_df["Oil_Volume_m3"] +
        0.25 * region_df["Plastic_Density_items_per_km2"] +
        0.10 * region_df["Persistence_days"] +
        0.10 * region_df["Frequency_events_per_year"]
    )

    # Severity classification
    def classify(val):
        if val <= 0.2: return "Very Low"
        elif val <= 0.4: return "Low"
        elif val <= 0.6: return "Medium"
        elif val <= 0.8: return "High"
        else: return "Extreme"

    region_df["Severity_Level"] = region_df["Severity_Index"].apply(classify)

    # Vibrant blue-purple color palette
    color_map = {
        "Very Low": "#a3e4ff",   # very light cyan-blue
        "Low": "#4db8ff",        # sky blue
        "Medium": "#1a75ff",     # bright blue
        "High": "#0d47a1",       # deep navy blue
        "Extreme": "#7b1fa2"     # vibrant purple
    }

    emoji_map = {
        "Very Low": "🟦",
        "Low": "🔹",
        "Medium": "🔷",
        "High": "🔹",
        "Extreme": "🟪"
    }

    # Initialize map
    m = folium.Map(
        location=center,
        zoom_start=zoom,
        tiles="cartodbpositron",
        control_scale=True
    )

    # FeatureGroups
    fg_heat = folium.FeatureGroup(name="🔥 Pollution Heatmap", show=True)
    fg_markers = folium.FeatureGroup(name="📍 Severity Markers", show=True)

    # Heatmap
    HeatMap(
        [[r.Latitude, r.Longitude, r.Severity_Index] for r in region_df.itertuples()],
        radius=40,
        blur=32,
        min_opacity=0.5,
        max_zoom=6
    ).add_to(fg_heat)

    # Blue-purple markers
    for _, row in region_df.iterrows():
        severity = row["Severity_Index"]
        level = row["Severity_Level"]
        color = color_map[level]

        core_radius = 10 + severity * 14
        glow_radius = core_radius + 8

        popup_html = f"""
        <div style="font-size:14px">
        <b>{emoji_map[level]} {level} Severity</b><br><hr>
        <b>Year:</b> {row['Year']}<br>
        <b>Severity Index:</b> {severity:.3f}<br><hr>
        🛢 Oil Area: {row['Oil_Area_km2']:.2f}<br>
        🧪 Oil Volume: {row['Oil_Volume_m3']:.2f}<br>
        🧴 Plastic Density: {row['Plastic_Density_items_per_km2']:.2f}<br>
        ⏱ Persistence: {row['Persistence_days']:.2f}<br>
        🔁 Frequency: {row['Frequency_events_per_year']:.2f}
        </div>
        """

        # Glow
        folium.CircleMarker(
            [row["Latitude"], row["Longitude"]],
            radius=glow_radius,
            color=color,
            weight=0,
            fill=True,
            fill_color=color,
            fill_opacity=0.35
        ).add_to(fg_markers)

        # Core
        folium.CircleMarker(
            [row["Latitude"], row["Longitude"]],
            radius=core_radius,
            color="#ffffff",
            weight=2,
            fill=True,
            fill_color=color,
            fill_opacity=0.95,
            popup=popup_html
        ).add_to(fg_markers)

    # Timeline
    features = []
    for _, row in df[df["Region"] == region].iterrows():
        severity_val = (
            0.30*row["Oil_Area_km2"] +
            0.25*row["Oil_Volume_m3"] +
            0.25*row["Plastic_Density_items_per_km2"] +
            0.10*row["Persistence_days"] +
            0.10*row["Frequency_events_per_year"]
        )
        level = classify(severity_val)
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [row["Longitude"], row["Latitude"]]},
            "properties": {
                "time": f"{row['Year']}-01-01",
                "icon": "circle",
                "iconstyle": {"fillColor": color_map[level], "fillOpacity": 0.7, "radius": 6}
            }
        })

    TimestampedGeoJson(
        {"type": "FeatureCollection", "features": features},
        period="P1Y",
        duration="P1Y",
        auto_play=False,
        loop=False,
        max_speed=1
    ).add_to(m)

    # Add feature groups
    fg_heat.add_to(m)
    fg_markers.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)

    # Save map
    os.makedirs("static/heatmaps", exist_ok=True)
    filename = f"{region.replace(' ','_')}_{year}_bluepurple.html"
    filepath = f"heatmaps/{filename}"
    m.save(f"static/{filepath}")

    # Severity graph data
    years = sorted(df[df["Region"] == region]["Year"].unique())
    severity_values = [
        round(
            df[(df["Region"] == region) & (df["Year"] == y)]
            .assign(SI=lambda x: (
                0.30*x["Oil_Area_km2"] +
                0.25*x["Oil_Volume_m3"] +
                0.25*x["Plastic_Density_items_per_km2"] +
                0.10*x["Persistence_days"] +
                0.10*x["Frequency_events_per_year"]
            ))["SI"].mean()*100, 2
        )
        for y in years
    ]

    confidence = max(severity_values)

    return filepath, confidence, {"years": [str(y) for y in years], "values": severity_values}
