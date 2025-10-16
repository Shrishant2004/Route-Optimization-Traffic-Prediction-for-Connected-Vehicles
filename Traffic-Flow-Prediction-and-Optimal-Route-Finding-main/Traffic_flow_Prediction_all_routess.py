import pandas as pd
import numpy as np
from collections import defaultdict
import heapq
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import warnings
from itertools import islice

warnings.filterwarnings("ignore")


class TrafficPredictor:
    def __init__(self):
        self.rfc = RandomForestClassifier(random_state=0)
        self.scaler = StandardScaler()
        self.is_trained = False

    def train(self, data_path):
        data = pd.read_csv(data_path)
        data['Traffic Situation'] = data['Traffic Situation'].replace(
            {'low': 1, 'normal': 2, 'high': 3, 'heavy': 4}
        )
        data['Day of the week'] = data['Day of the week'].replace(
            {'Monday': 1, 'Tuesday': 2, 'Wednesday': 3, 'Thursday': 4,
             'Friday': 5, 'Saturday': 6, 'Sunday': 7}
        )

        data['hour'] = pd.to_datetime(data['Time']).dt.hour
        data['minute'] = pd.to_datetime(data['Time']).dt.minute
        data['AM/PM'] = (data['Time'].str.split().str[1] == 'PM').astype(int)
        data = data.drop(columns=['Time'], axis=1)

        X = data[['Date', 'Day of the week', 'CarCount', 'BikeCount', 'BusCount',
                  'TruckCount', 'Total', 'hour', 'minute', 'AM/PM']]
        y = data['Traffic Situation'].values

        self.scaler.fit(X)
        X_scaled = self.scaler.transform(X)
        self.rfc.fit(X_scaled, y)
        self.is_trained = True

    def predict(self, day, time, vehicles):
        if not self.is_trained:
            raise Exception("Model needs to be trained first")

        hour, minute, second = map(int, time.split(':'))
        am_pm = 1 if hour >= 12 else 0
        hour = hour % 12

        total_vehicles = sum(vehicles.values())
        input_data = pd.DataFrame([[
            0,
            day,
            vehicles.get('cars', 0),
            vehicles.get('bikes', 0),
            vehicles.get('buses', 0),
            vehicles.get('trucks', 0),
            total_vehicles,
            hour,
            minute,
            am_pm
        ]], columns=['Date', 'Day of the week', 'CarCount', 'BikeCount', 'BusCount',
                     'TruckCount', 'Total', 'hour', 'minute', 'AM/PM'])

        input_scaled = self.scaler.transform(input_data)
        return self.rfc.predict(input_scaled)[0]


class TrafficAwareCityGraph:
    def __init__(self):
        self.edges = defaultdict(dict)
        self.G = nx.Graph()
        self.traffic_predictor = TrafficPredictor()
        self.traffic_situations = {1: 'Low', 2: 'Normal', 3: 'High', 4: 'Heavy'}

    def train_traffic_model(self, data_path):
        self.traffic_predictor.train(data_path)

    def add_edge(self, from_node, to_node, distance, vehicles):
        self.edges[from_node][to_node] = {
            'distance': distance,
            'vehicles': vehicles
        }
        self.edges[to_node][from_node] = self.edges[from_node][to_node]
        self.G.add_edge(from_node, to_node, distance=distance)

    def get_traffic_weight(self, traffic_level):
        weights = {1: 1.0, 2: 1.5, 3: 2.0, 4: 3.0}
        return weights.get(traffic_level, 1.0)

    def get_edge_cost(self, current, next_node, day, time):
        edge_info = self.edges[current][next_node]
        base_distance = edge_info['distance']

        traffic_level = self.traffic_predictor.predict(
            day,
            time,
            edge_info['vehicles']
        )

        traffic_weight = self.get_traffic_weight(traffic_level)
        return base_distance * traffic_weight, traffic_level

    def get_neighbors(self, node):
        return list(self.edges[node].keys())

    def find_all_paths(self, start, goal, day, time, max_paths=5):
        paths_info = []

        def get_path_details(path):
            total_cost = 0
            distance = 0
            traffic_info = []

            for i in range(len(path) - 1):
                current, next_node = path[i], path[i + 1]
                edge_cost, traffic_level = self.get_edge_cost(current, next_node, day, time)
                edge_distance = self.edges[current][next_node]['distance']

                total_cost += edge_cost
                distance += edge_distance
                traffic_info.append({
                    'segment': f'{current}-{next_node}',
                    'distance': edge_distance,
                    'traffic_level': self.traffic_situations[traffic_level],
                    'segment_cost': edge_cost
                })

            return {
                'path': path,
                'total_cost': total_cost,
                'total_distance': distance,
                'traffic_info': traffic_info
            }

        # Initial A* search
        frontier = []
        heapq.heappush(frontier, (0, start, []))
        came_from = {start: None}
        cost_so_far = {start: 0}
        paths_found = []

        while frontier and len(paths_info) < max_paths:
            current_cost, current, blocked_edges = heapq.heappop(frontier)

            if current == goal:
                path = []
                curr = current
                while curr is not None:
                    path.append(curr)
                    curr = came_from.get(curr)
                path.reverse()

                if path not in paths_found:
                    paths_found.append(path)
                    path_details = get_path_details(path)
                    paths_info.append(path_details)

                    # Add edges from this path to blocked_edges for next iteration
                    new_blocked = list(zip(path[:-1], path[1:]))
                    blocked_edges = blocked_edges + new_blocked

            for next_node in self.get_neighbors(current):
                if (current, next_node) in blocked_edges or (next_node, current) in blocked_edges:
                    continue

                edge_cost, _ = self.get_edge_cost(current, next_node, day, time)
                new_cost = cost_so_far[current] + edge_cost

                if next_node not in cost_so_far or new_cost < cost_so_far[next_node]:
                    cost_so_far[next_node] = new_cost
                    priority = new_cost
                    heapq.heappush(frontier, (priority, next_node, blocked_edges))
                    came_from[next_node] = current

        return paths_info

    def visualize_routes(self, paths_info):
        plt.figure(figsize=(15, 10))
        pos = nx.spring_layout(self.G)

        # Draw all nodes and edges
        nx.draw_networkx_nodes(self.G, pos, node_color='lightblue', node_size=1500)
        nx.draw_networkx_labels(self.G, pos)
        nx.draw_networkx_edges(self.G, pos, width=1, alpha=0.2)

        edge_labels = nx.get_edge_attributes(self.G, 'distance')
        edge_labels = {k: f'{v} km' for k, v in edge_labels.items()}
        nx.draw_networkx_edge_labels(self.G, pos, edge_labels=edge_labels)

        # Draw each path with different colors
        colors = ['red', 'blue', 'green', 'purple', 'orange']
        for i, path_info in enumerate(paths_info):
            path = path_info['path']
            if len(path) > 1:
                path_edges = list(zip(path[:-1], path[1:]))
                nx.draw_networkx_edges(self.G, pos, edgelist=path_edges,
                                       edge_color=colors[i], width=3,
                                       label=f'Route {i + 1} (Cost: {path_info["total_cost"]:.2f})')

        plt.title("Traffic Route Map with Multiple Paths")
        plt.legend()
        plt.axis('off')
        plt.show()


def print_route_details(paths_info):
    """Print detailed information about each route."""
    print("\nDetailed Route Information:")
    print("=" * 80)

    for i, path_info in enumerate(paths_info, 1):
        print(f"\nRoute {i}:")
        print("-" * 40)
        print(f"Path: {' -> '.join(path_info['path'])}")
        print(f"Total Distance: {path_info['total_distance']:.2f} km")
        print(f"Total Cost (with traffic): {path_info['total_cost']:.2f} units")
        print("\nAll Route Details:")
        print("Route\t\tDistance\tTraffic Level\tRoute Cost")
        print("-" * 60)
        for segment in path_info['traffic_info']:
            print(
                f"{segment['segment']}\t{segment['distance']} km\t\t{segment['traffic_level']}\t\t{segment['segment_cost']:.2f}")
        print()


def main():
    city = TrafficAwareCityGraph()

    city.train_traffic_model('TrafficDataSet.csv')

    print("\nEnter city connections:")
    num_edges = int(input("Enter number of edges: "))

    for i in range(num_edges):
        print(f"\nEdge {i + 1}")
        from_node = input("From city: ")
        to_node = input("To city: ")
        distance = float(input("Distance (km): "))

        vehicles = {
            'cars': int(input("Number of cars: ")),
            'bikes': int(input("Number of bikes: ")),
            'buses': int(input("Number of buses: ")),
            'trucks': int(input("Number of trucks: "))
        }

        city.add_edge(from_node, to_node, distance, vehicles)

    print("\nRoute Planning:")
    start = input("Enter start city: ")
    goal = input("Enter destination city: ")
    day = int(input("Enter day (1-7, where 1 is Monday): "))
    time = input("Enter time (HH:MM:SS): ")

    paths_info = city.find_all_paths(start, goal, day, time)

    if paths_info:
        print_route_details(paths_info)
        city.visualize_routes(paths_info)
    else:
        print("\nNo routes found between these cities.")


if __name__ == "__main__":
    main()