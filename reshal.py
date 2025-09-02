import numpy as np
import networkx as nx
from typing import Dict, List, Tuple, Set
import matplotlib.pyplot as plt
import math
import random

class QKDHeuristicAllocator:
    """
    Heuristic algorithm for QKD network allocation with receiver sharing
    Based on RESHAL (Receiver Sharing Algorithm) approach
    Now includes distance-based capacity model
    """
    
    def __init__(self, G: nx.Graph, T_M: np.ndarray, link_lengths: Dict[Tuple[int, int], float],
                 L: int = 256, T: float = 3600, t_s_ratio: float = 0.1):
        """
        Initialize the QKD allocator with distance-based capacity
        
        Args:
            G: Network topology graph
            T_M: Traffic matrix - T_M[i][j] is key demand for link (i,j) in keys/s
            link_lengths: Dictionary mapping (i,j) to distance in km
            L: Key length in bits (128, 256, or 512)
            T: Total time period in seconds
            t_s_ratio: Switching overhead ratio (default 0.1 for 10%)
        """
        self.G = G
        self.T_M = T_M
        self.link_lengths = link_lengths
        self.L = L
        self.T = T
        self.t_s = t_s_ratio * T
        self.nodes = sorted(list(G.nodes()))
        self.N = len(self.nodes)
        
        # Results
        self.rx_allocation = {}
        self.tx_allocation = {}
        self.quantum_channels = []
    
    def get_qkd_capacity_bits(self, distance_km: float) -> float:
        """
        Conservative DV-QKD capacity (bits/s)
        """
        if distance_km <= 10:
            return 10000
        elif distance_km <= 25:
            return 2000
        elif distance_km <= 50:
            return 400
        elif distance_km <= 75:
            return 50
        elif distance_km <= 100:
            return 5
        else:
            return 0
    
    def allocate_receivers_heuristic(self) -> Dict:
        """
        The heuristic algorithm that decides Tx/Rx directions to minimize devices
        """
        for node in self.G.nodes():
            self.rx_allocation[node] = 0
            self.tx_allocation[node] = 0
        
        rx_time_usage = {node: 0 for node in self.G.nodes()}
        tx_channel_count = {node: 0 for node in self.G.nodes()}
        allocated_demands = set()
        
        all_demands = set()
        for i in range(self.N):
            for j in range(i + 1, self.N):
                node1 = self.nodes[i]
                node2 = self.nodes[j]
                if (self.T_M[i][j] > 0 or self.T_M[j][i] > 0) and self.G.has_edge(node1, node2):
                    all_demands.add(tuple(sorted((node1, node2))))
        
        while len(allocated_demands) < len(all_demands):
            nodes_by_suitability = []
            for node in self.G.nodes():
                count = 0
                total_demand = 0
                for neighbor in self.G.neighbors(node):
                    demand_key = tuple(sorted((node, neighbor)))
                    if demand_key not in allocated_demands:
                        node_idx = self.nodes.index(node)
                        neighbor_idx = self.nodes.index(neighbor)
                        demand = max(self.T_M[node_idx][neighbor_idx], self.T_M[neighbor_idx][node_idx])
                        if demand > 0:
                            count += 1
                            total_demand += demand
                if count > 0:
                    nodes_by_suitability.append((count, total_demand, node))
            
            if not nodes_by_suitability:
                break
            
            nodes_by_suitability.sort(key=lambda x: (x[0], x[1]), reverse=True)
            best_rx_node = nodes_by_suitability[0][2]
            
            for neighbor in self.G.neighbors(best_rx_node):
                demand_key = tuple(sorted((best_rx_node, neighbor)))
                
                if demand_key not in allocated_demands:
                    best_rx_node_idx = self.nodes.index(best_rx_node)
                    neighbor_idx = self.nodes.index(neighbor)
                    demand = max(self.T_M[best_rx_node_idx][neighbor_idx], self.T_M[neighbor_idx][best_rx_node_idx])
                    
                    if demand > 0:
                        distance = self.link_lengths.get(demand_key) or self.link_lengths.get(tuple(reversed(demand_key)))
                        link_capacity_bits = self.get_qkd_capacity_bits(distance)
                        
                        if link_capacity_bits > 0:
                            time_needed = (demand * self.L / link_capacity_bits) * self.T + self.t_s
                            
                            self.quantum_channels.append((neighbor, best_rx_node, demand))
                            allocated_demands.add(demand_key)
                            
                            rx_time_usage[best_rx_node] += time_needed
                            tx_channel_count[neighbor] += 1
        
        for node in self.G.nodes():
            self.rx_allocation[node] = math.ceil(rx_time_usage[node] / self.T) if rx_time_usage[node] > 0 else 0
            self.tx_allocation[node] = tx_channel_count[node]
        
        return self.get_results()
    
    def compute_no_sharing_devices(self) -> Tuple[int, int]:
        """
        Compute number of devices needed without sharing (baseline)
        """
        total_pairs = 0
        
        for i in range(self.N):
            for j in range(i + 1, self.N):
                node1 = self.nodes[i]
                node2 = self.nodes[j]
                
                if self.G.has_edge(node1, node2):
                    demand_key = tuple(sorted((node1, node2)))
                    demand = max(self.T_M[i][j], self.T_M[j][i])
                    if demand > 0:
                        distance = self.link_lengths.get(demand_key) or self.link_lengths.get(tuple(reversed(demand_key)))
                        link_capacity_bits = self.get_qkd_capacity_bits(distance)
                        
                        if link_capacity_bits > 0:
                            time_needed = (demand * self.L / link_capacity_bits) * self.T + self.t_s
                            pairs_needed = math.ceil(time_needed / self.T)
                            total_pairs += pairs_needed
                        
        return total_pairs, total_pairs
    
    def get_results(self) -> Dict:
        """
        Get allocation results
        """
        total_rx = sum(self.rx_allocation.values())
        total_tx = sum(self.tx_allocation.values())
        
        baseline_tx, baseline_rx = self.compute_no_sharing_devices()
        
        return {
            'rx_allocation': self.rx_allocation,
            'tx_allocation': self.tx_allocation,
            'total_receivers': total_rx,
            'total_transmitters': total_tx,
            'total_devices': total_rx + total_tx,
            'baseline_devices': baseline_tx + baseline_rx,
            'savings': (baseline_tx + baseline_rx) - (total_rx + total_tx),
            'quantum_channels': self.quantum_channels,
        }
    
    def print_allocation(self):
        """
        Print allocation results with link capacity information
        """
        results = self.get_results()
        
        print("=" * 80)
        print("QKD NETWORK ALLOCATION RESULTS")
        print("=" * 80)
        
        print(f"\nNetwork Parameters:")
        print(f"  - Number of nodes: {self.N}")
        print(f"  - Key length: {self.L} bits")
        print(f"  - Time period: {self.T} seconds")
        print(f"  - Switching overhead: {self.t_s:.1f} seconds ({self.t_s/self.T*100:.1f}%)")
        
        print(f"\n┌{'─'*78}┐")
        print(f"│ {'Link Capacities, Chosen Demands & Ranges':<76} │")
        print(f"├{'─'*78}┤")
        
        # Get node indices for T_M lookup
        node_to_idx = {node: i for i, node in enumerate(self.nodes)}
        
        for (i, j), distance in sorted(self.link_lengths.items()):
            capacity_bits = self.get_qkd_capacity_bits(distance)
            capacity_keys = capacity_bits / self.L
            
            max_demand_keys_s = ((self.T - self.t_s) / self.T) * capacity_keys
            min_demand_keys_s = 0.1 if capacity_bits > 0 else 0
            
            chosen_demand = self.T_M[node_to_idx[i]][node_to_idx[j]]
            
            range_str = f"[{min_demand_keys_s:.1f}, {max_demand_keys_s:.1f}]"
            
            print(f"│ Link ({i:2d},{j:2d}): {distance:3.0f}km → C: {capacity_keys:4.1f}k/s, D: {chosen_demand:4.1f}k/s, Range: {range_str:<18}│")
        print(f"└{'─'*78}┘")
        
        print(f"\n┌{'─'*78}┐")
        print(f"│ {'Node Allocation Details':<76} │")
        print(f"├{'─'*78}┤")
        
        for node in sorted(self.G.nodes()):
            rx = self.rx_allocation.get(node, 0)
            tx = self.tx_allocation.get(node, 0)
            
            print(f"│ Node {node:2d}: Rx={rx:2d}, Tx={tx:2d}                                                │")
            
            channels_as_tx_info = []
            for (tx_n, rx_n, d) in self.quantum_channels:
                if tx_n == node:
                    demand_key = tuple(sorted((tx_n, rx_n)))
                    distance = self.link_lengths.get(demand_key) or self.link_lengths.get(tuple(reversed(demand_key)))
                    link_capacity_bits = self.get_qkd_capacity_bits(distance)
                    time_needed = (d * self.L / link_capacity_bits) * self.T + self.t_s
                    channels_as_tx_info.append((rx_n, d, time_needed))
            
            if channels_as_tx_info:
                tx_str = ', '.join([f"→{rx}:{d:.1f}k/s ({time:.1f}s)" for rx, d, time in channels_as_tx_info])
                print(f"│   As Tx: {tx_str:<66} │")
            
            channels_as_rx_info = []
            for (tx_n, rx_n, d) in self.quantum_channels:
                if rx_n == node:
                    demand_key = tuple(sorted((tx_n, rx_n)))
                    distance = self.link_lengths.get(demand_key) or self.link_lengths.get(tuple(reversed(demand_key)))
                    link_capacity_bits = self.get_qkd_capacity_bits(distance)
                    time_needed = (d * self.L / link_capacity_bits) * self.T + self.t_s
                    channels_as_rx_info.append((tx_n, d, time_needed))
            
            if channels_as_rx_info:
                rx_str = ', '.join([f"←{tx}:{d:.1f}k/s ({time:.1f}s)" for tx, d, time in channels_as_rx_info])
                print(f"│   As Rx: {rx_str:<66} │")
            
            if node != max(self.G.nodes()):
                print(f"├{'─'*78}┤")
        
        print(f"└{'─'*78}┘")
        
        print(f"\n┌{'─'*78}┐")
        print(f"│ {'Device Summary':<76} │")
        print(f"├{'─'*78}┤")
        print(f"│ {'With Receiver Sharing:':<76} │")
        print(f"│   - Total QKD Transmitters: {results['total_transmitters']:<45} │")
        print(f"│   - Total QKD Receivers: {results['total_receivers']:<48} │")
        print(f"│   - Total Devices: {results['total_devices']:<53} │")
        print(f"├{'─'*78}┤")
        print(f"│ {'Without Sharing (Baseline):':<76} │")
        print(f"│   - Total Devices: {results['baseline_devices']:<53} │")
        print(f"├{'─'*78}┤")
        savings_text = f"SAVINGS: {results['savings']:>3} devices ({results['savings']/max(results['baseline_devices'],1)*100:.1f}% reduction)"
        print(f"│ {savings_text:<76} │")
        print(f"└{'─'*78}┘")
        
        print("\n" + "=" * 80)


def get_qkd_capacity_bits(distance_km: float) -> float:
    """
    Helper function to get DV-QKD capacity (bits/s)
    """
    if distance_km <= 10:
        return 10000
    elif distance_km <= 25:
        return 2000
    elif distance_km <= 50:
        return 400
    elif distance_km <= 75:
        return 50
    elif distance_km <= 100:
        return 5
    else:
        return 0

def generate_realistic_traffic(G: nx.Graph, link_lengths: Dict, L: int, T: float, t_s_ratio: float) -> np.ndarray:
    """
    Generates a traffic matrix with demands guaranteed to be servable.
    """
    nodes = sorted(list(G.nodes()))
    N = len(nodes)
    T_M = np.zeros((N, N))
    t_s = t_s_ratio * T
    
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    
    # Iterate over unique links to avoid double-generation
    for (u, v), distance in link_lengths.items():
        capacity_bits = get_qkd_capacity_bits(distance)
        
        if capacity_bits > 0:
            # Solve for D from the time equation
            # (D * L / C_bits) * T + t_s <= T
            # D * L / C_bits <= (T - t_s) / T
            # D <= (T - t_s) / T * C_bits / L
            max_demand_keys_s = ((T - t_s) / T) * (capacity_bits / L)
            
            # Set a lower bound to ensure non-zero demands on active links
            min_demand_keys_s = 0.1
            
            # Choose a random demand from the valid range
            demand = random.uniform(min_demand_keys_s, max_demand_keys_s)
            
            u_idx = node_to_idx[u]
            v_idx = node_to_idx[v]
            T_M[u_idx][v_idx] = demand
            
    return T_M

def create_real_network():
    """
    Creates the network topology with fixed link lengths.
    """
    G = nx.Graph()
    nodes = list(range(1, 11))
    G.add_nodes_from(nodes)
    
    link_lengths = {
        (1, 2): 24, (1, 3): 37, (1, 7): 33, (2, 3): 40, (2, 5): 17,
        (2, 7): 32, (3, 4): 33, (4, 6): 43, (4, 10): 44, (5, 6): 31,
        (5, 8): 15, (6, 9): 39, (6, 10): 36, (7, 8): 29, (8, 9): 21
    }
    
    for edge in link_lengths.keys():
        G.add_edge(edge[0], edge[1])
        
    return G, link_lengths


def visualize_network_with_distances(G: nx.Graph, allocator: QKDHeuristicAllocator):
    """
    Visualizes the network with two subplots and saves each to a separate PDF.
    """
    pos = nx.spring_layout(G, seed=42)

    # --- Create and save the Network Topology figure ---
    fig_topo, ax_topo = plt.subplots(figsize=(10, 8))
    
    # Nodes and labels with black outlines
    nx.draw_networkx_nodes(G, pos, node_color='lightgray', node_size=1500, edgecolors='black', linewidths=2, ax=ax_topo)
    labels_nodes_only = {n: str(n) for n in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels_nodes_only, font_size=10, font_weight='bold', ax=ax_topo, font_color='black')
    
    # Links are now black
    nx.draw_networkx_edges(G, pos, edge_color='black', width=2, alpha=0.5, ax=ax_topo)
    
    edge_labels = {}
    for (i, j), distance in allocator.link_lengths.items():
        capacity_bits = allocator.get_qkd_capacity_bits(distance)
        edge_labels[(i, j)] = f"{distance}km\n{capacity_bits:.0f}b/s"
        
    # Edge labels font size increased and color set to black
    nx.draw_networkx_edge_labels(G, pos, edge_labels, font_size=10, ax=ax_topo, font_color='black')
    
    ax_topo.axis('off')
    plt.tight_layout()
    plt.savefig('network_topology_man.pdf', bbox_inches='tight')
    plt.close(fig_topo)

    # --- Create and save the Device Allocation figure ---
    fig_alloc, ax_alloc = plt.subplots(figsize=(10, 8))
    
    node_colors = []
    for n in G.nodes():
        has_tx = allocator.tx_allocation.get(n, 0) > 0
        has_rx = allocator.rx_allocation.get(n, 0) > 0
        if has_tx and has_rx: node_colors.append('#FFD700')  # Gold for both
        elif has_rx: node_colors.append('#87CEEB')  # SkyBlue for Rx only
        elif has_tx: node_colors.append('#FFA07A')  # LightSalmon for Tx only
        else: node_colors.append('#D3D3D3')  # Light gray for none
    
    # Nodes and labels with black outlines and black font
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=1500, edgecolors='black', linewidths=2, ax=ax_alloc)
    labels_with_alloc = {n: f"{n}\n{allocator.tx_allocation.get(n,0)}Tx/{allocator.rx_allocation.get(n,0)}Rx" 
              for n in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels_with_alloc, font_size=8, font_weight='bold', ax=ax_alloc, font_color='black')
    
    # Links are now black
    nx.draw_networkx_edges(G, pos, edge_color='black', width=2, alpha=0.5, ax=ax_alloc)
    
    for tx_node, rx_node, demand in allocator.quantum_channels:
        if G.has_edge(tx_node, rx_node):
            x1, y1 = pos[tx_node]; x2, y2 = pos[rx_node]
            ax_alloc.annotate('', xy=(x2, y2), xytext=(x1, y1),
                        arrowprops=dict(arrowstyle='->', color='red', lw=2, alpha=0.7))
    
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#FFA07A', edgecolor='black', label='QTx only'),
        Patch(facecolor='#87CEEB', edgecolor='black', label='QRx only'),
        Patch(facecolor='#FFD700', edgecolor='black', label='QTx & QRx'),
        Patch(facecolor='#D3D3D3', edgecolor='black', label='No devices')
    ]
    ax_alloc.legend(handles=legend_elements, loc='upper right', fontsize=9)
    
    ax_alloc.axis('off')
    plt.tight_layout()
    plt.savefig('device_allocation.pdf', bbox_inches='tight')
    plt.close(fig_alloc)

    # --- Display the combined figure (for on-screen viewing) ---
    fig_combined, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))
    
    # Left Subplot: Network Topology
    ax1.set_title("Network Topology & Capacities", fontsize=16, fontweight='bold')
    nx.draw_networkx_nodes(G, pos, node_color='lightgray', node_size=1500, edgecolors='black', linewidths=2, ax=ax1)
    nx.draw_networkx_labels(G, pos, labels_nodes_only, font_size=10, font_weight='bold', ax=ax1, font_color='black')
    nx.draw_networkx_edges(G, pos, edge_color='black', width=2, alpha=0.5, ax=ax1)
    nx.draw_networkx_edge_labels(G, pos, edge_labels, font_size=10, ax=ax1, font_color='black')
    ax1.axis('off')
    
    # Right Subplot: Device Allocation
    ax2.set_title("Device Allocation & Quantum Channels", fontsize=16, fontweight='bold')
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=1500, edgecolors='black', linewidths=2, ax=ax2)
    nx.draw_networkx_labels(G, pos, labels_with_alloc, font_size=8, font_weight='bold', ax=ax2, font_color='black')
    nx.draw_networkx_edges(G, pos, edge_color='black', width=2, alpha=0.5, ax=ax2)
    for tx_node, rx_node, demand in allocator.quantum_channels:
        if G.has_edge(tx_node, rx_node):
            x1, y1 = pos[tx_node]; x2, y2 = pos[rx_node]
            ax2.annotate('', xy=(x2, y2), xytext=(x1, y1),
                         arrowprops=dict(arrowstyle='->', color='red', lw=2, alpha=0.7))
    ax2.legend(handles=legend_elements, loc='upper right', fontsize=9)
    ax2.axis('off')
    
    plt.tight_layout()
    plt.show()

# Example usage
if __name__ == "__main__":
    G, link_lengths = create_real_network()
    
    L_value = 256
    T_value = 3600
    t_s_ratio_value = 0.1
    
    T_M = generate_realistic_traffic(G, link_lengths, L_value, T_value, t_s_ratio_value)
    
    allocator = QKDHeuristicAllocator(
        G=G,
        T_M=T_M,
        link_lengths=link_lengths,
        L=L_value,
        T=T_value,
        t_s_ratio=t_s_ratio_value
    )
    
    results = allocator.allocate_receivers_heuristic()
    
    allocator.print_allocation()
    
    visualize_network_with_distances(G, allocator)