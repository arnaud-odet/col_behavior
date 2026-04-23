import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from shapely.affinity import rotate
import numpy as np


def process_field(field_dict):
    # Create a GeoDataFrame with latitude and longitude coordinates
    data = {
        'lat': [field_dict[key] for key in field_dict.keys() if key[-3:] == 'lat' ],
        'lon': [field_dict[key] for key in field_dict.keys() if key[-3:] == 'lon' ]
    }
    pts = gpd.GeoDataFrame(data, geometry=gpd.points_from_xy(data['lon'], data['lat']), crs='EPSG:4326')

    # Transform coordinates
    pts = pts.to_crs(field_dict['to_crs_str'])

    # Create a polygon
    poly = pts.unary_union.convex_hull
    # Calculate centroid of the polygon
    centroid = poly.centroid

    # Calculate the differences in coordinates for angle calculation
    se = np.array(pts.geometry[0].xy).T[0]
    ne = np.array(pts.geometry[1].xy).T[0]
    dy = ne[1] - se[1]
    dx = ne[0] - se[0]

    # Calculate angle
    angle = np.arctan(dx/dy)
    

    # Rotate the polygon
    poly2 = rotate(poly, np.rad2deg(angle), origin=centroid)
    poly2
    # Get bounding box coordinates
    xmin, ymin, _, _ = poly2.bounds

    angle = angle + np.pi /2

    # Rotate coordinates
    origin = [xmin,ymin]
    field = np.column_stack((pts.geometry.x, pts.geometry.y))
    rotated_field = np.dot(field - origin, [[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    min_translation = rotated_field.min(axis=0)
    rotated_field = rotated_field - min_translation
    rotated_field = rotated_field[np.lexsort((rotated_field[:,1], rotated_field[:,0]))]
    
    return rotated_field, origin, min_translation, angle

def process_player_xy(gps_df, field_dict, origin, translation, angle):
    gdf = gpd.GeoDataFrame(gps_df, geometry=gpd.points_from_xy(gps_df['Longitude'], gps_df['Latitude']), crs='EPSG:4326')
    gdf = gdf.to_crs(field_dict['to_crs_str'])
    pl_raw = np.column_stack((gdf.geometry.x, gdf.geometry.y))
    pl_proc = np.dot(pl_raw - origin, [[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    pl_proc = pl_proc - translation
    
    return pl_proc