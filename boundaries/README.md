# District boundaries (not included)

The analysis uses GADM version 4.1 level-2 (district) boundaries for Bangladesh. The GADM licence does not allow redistribution, so the files are not in this repository.

1. Download the Bangladesh shapefile from https://gadm.org/download_country.html (version 4.1, `gadm41_BGD_shp.zip`).
2. Convert level 2 to GeoJSON (for example with GeoPandas: `gpd.read_file('gadm41_BGD_2.shp').to_file('bangladesh_adm2_districts_gadm41.geojson')`), optionally simplified, and save it here as `bangladesh_adm2_districts_gadm41_simplified.geojson`.

Without a boundary file the code still runs: it tries the public geoBoundaries ADM2 service once and otherwise skips the maps and spatial statistics, and says so.
