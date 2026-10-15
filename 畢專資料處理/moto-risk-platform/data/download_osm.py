import osmnx as ox

# 抓取台北市的道路網路（車行道路）
print("正在下載台北市路網資料，可能需要幾分鐘...")
G = ox.graph_from_place("Taipei, Taiwan", network_type='drive')

# 轉成 GeoDataFrame，分別存節點（路口）跟邊（道路）
nodes, edges = ox.graph_to_gdfs(G)

# 存成檔案，之後方便讀取
nodes.to_csv('osm_intersections.csv')
edges.to_csv('osm_roads.csv')

print(f"完成！共 {len(nodes)} 個路口節點、{len(edges)} 條道路邊")
print("\n節點資料欄位：", list(nodes.columns))
print("\n邊資料欄位：", list(edges.columns))