import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import plotly.graph_objects as go
import os

def generate_prediction_heatmap(waterbody_choice):
    # ------------------ Load dataset ------------------
    df = pd.read_csv("indian_ocean_latlon_pollution_heatmap_dataset.csv")
    
    waterbody_map = {"1": "Indian Ocean", "2": "Bay of Bengal", "3": "Arabian Sea"}
    if waterbody_choice not in waterbody_map:
        raise ValueError("Invalid waterbody choice")
    
    waterbody = waterbody_map[waterbody_choice]
    
    # ------------------ Prediction setup ------------------
    future_years = np.arange(2024, 2031)
    features = ["Oil_Area_km2", "Plastic_Density_items_per_km2"]
    predictions = []

    for (lat, lon), g in df.groupby(["Latitude", "Longitude"]):
        for feature in features:
            X = g["Year"].values.reshape(-1, 1)
            y = g[feature].values
            model = LinearRegression()
            model.fit(X, y)
            preds = np.clip(model.predict(future_years.reshape(-1, 1)), 0, None)
            for yr, val in zip(future_years, preds):
                rec = next((p for p in predictions if p["Latitude"]==lat and p["Longitude"]==lon and p["Year"]==yr), None)
                if rec:
                    rec[feature] = val
                else:
                    predictions.append({"Latitude": lat, "Longitude": lon, "Year": yr, feature: val})

    pred_df = pd.DataFrame(predictions).fillna(0)
    
    # Filter by waterbody locations
    locs = df[df["Region"] == waterbody][["Latitude", "Longitude"]].drop_duplicates()
    data_pred = pred_df.merge(locs, on=["Latitude", "Longitude"], how="inner")
    data_pred["Plastic_Density_items_per_km2"] += 0.05  # avoid zero-size markers

    # Global normalization
    size_max = data_pred["Plastic_Density_items_per_km2"].max()
    color_min = data_pred["Oil_Area_km2"].min()
    color_max = data_pred["Oil_Area_km2"].max()
    sizeref = 2.0 * size_max / (50 ** 2)

    # Create year-wise traces
    years = sorted(data_pred["Year"].unique())
    traces = []
    for i, yr in enumerate(years):
        d = data_pred[data_pred["Year"] == yr]
        traces.append(go.Scattermapbox(
            lat=d["Latitude"],
            lon=d["Longitude"],
            mode="markers",
            visible=True if i == 0 else False,
            marker=dict(
                size=d["Plastic_Density_items_per_km2"],
                sizemode="area",
                sizeref=sizeref,
                color=d["Oil_Area_km2"],
                cmin=color_min,
                cmax=color_max,
                colorscale="Viridis",
                showscale=True
            ),
            hovertemplate="<b>Oil Area:</b> %{marker.color:.2f} km²<br>"
                          "<b>Plastic Density:</b> %{marker.size:.2f}<extra></extra>"
        ))

    # Dropdown buttons
    buttons = []
    for i, yr in enumerate(years):
        vis = [False]*len(years)
        vis[i] = True
        buttons.append(dict(label=str(yr), method="update", args=[{"visible": vis}, {"title": f"{waterbody} Pollution Heatmap – {yr}"}]))

    layout = go.Layout(
        updatemenus=[dict(buttons=buttons, direction="down", x=0.02, y=0.97)],
        mapbox=dict(style="open-street-map", zoom=3,
                    center=dict(lat=data_pred["Latitude"].mean(), lon=data_pred["Longitude"].mean())),
        title=f"{waterbody} Pollution Heatmap – {years[0]}",
        margin=dict(l=0,r=0,t=50,b=0)
    )

    fig = go.Figure(data=traces, layout=layout)

    # Save HTML
    os.makedirs("static/predictions", exist_ok=True)
    filepath = f"predictions/{waterbody.replace(' ','_')}_prediction.html"
    fig.write_html(f"static/{filepath}")

    return filepath
