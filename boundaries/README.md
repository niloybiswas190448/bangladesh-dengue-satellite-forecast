# District boundaries (not included)

The analysis uses GADM version 4.1 level-2 (district) boundaries for Bangladesh. The GADM licence does not allow redistribution, so the files are not in this repository.

1. Download the Bangladesh shapefile from https://gadm.org/download_country.html (version 4.1, `gadm41_BGD_shp.zip`).
2. Convert level 2 to GeoJSON (for example with GeoPandas: `gpd.read_file('gadm41_BGD_2.shp').to_file('bangladesh_adm2_districts_gadm41.geojson')`), optionally simplified, and save it here as `bangladesh_adm2_districts_gadm41_simplified.geojson`.

Without a boundary file the code still runs: it tries the public geoBoundaries ADM2 service once and otherwise skips the maps and spatial statistics, and says so.

## Natural Earth layers (figure maps only)
Figures 1 and 6 also draw neighbouring countries and rivers from Natural Earth (public domain). Download these two files into this folder without unzipping:
- `ne_10m_admin_0_countries.zip` — https://www.naturalearthdata.com/downloads/10m-cultural-vectors/
- `ne_10m_rivers_lake_centerlines.zip` — https://www.naturalearthdata.com/downloads/10m-physical-vectors/

The figure scripts expect the GeoJSON files to carry `District` and `Division` properties (renamed from GADM `NAME_2` and `NAME_1`, with district names spelled as in `data/`).
