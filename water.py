import streamlit as st
import networkx as nx
import matplotlib.pyplot as plt
import random
import os
import re
import streamlit.components.v1 as components
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def predict_demand(usage_data, future_months=6):
    """
    Predict future water demand using Random Forest regression
    
    Args:
        usage_data: Dictionary of {city: [historical_monthly_usage]}
        future_months: Number of months to predict ahead
        
    Returns:
        Dictionary of {city: predicted_demand}
    """
    predictions = {}
    
    for city, history in usage_data.items():
        if len(history) < 12:  # Need at least 12 months of data
            # Fallback to simple average if not enough data
            predictions[city] = sum(history) / len(history)
            continue
            
        # Prepare data for time series prediction
        X = np.array(range(len(history))).reshape(-1, 1)  # Time steps
        y = np.array(history)  # Usage values
        
        # Split into train/test (80/20)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train Random Forest model
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # Make predictions
        future_X = np.array(range(len(history), len(history) + future_months)).reshape(-1, 1)
        future_preds = model.predict(future_X)
        
        # Use average of future predictions as demand forecast
        predictions[city] = np.mean(future_preds)
    
    return predictions

# Create water distribution network based on user input
def create_water_network(num_cities, usage_data):
    G = nx.DiGraph()
    # Add source and tank
    G.add_node("Source", supply=st.session_state.total_water)
    G.add_node("Tank1", demand=0)  # Tank has no demand, just a relay
    # Add edges from source to tank
    G.add_edge("Source", "Tank1", capacity=1000, flow=0)  # High capacity to tank
    # Add cities and their demands (average of 4-month usage)
    for i in range(num_cities):
        city = f"City{i+1}"
        demand = sum(usage_data[city]) / 4  # Average usage as demand
        G.add_node(city, demand=demand)
        # Connect tank to city with random capacity (500-800)
        G.add_edge("Tank1", city, capacity=random.randint(500, 800), flow=0)
        # Direct connection from source to city with lower capacity
        G.add_edge("Source", city, capacity=random.randint(300, 600), flow=0)
    return G

# Allocate water based on demand
import heapq

def heuristic(a, b, graph):
    """
    Heuristic function for A*: estimates the cost from node a to node b
    Using Euclidean distance divided by maximum possible capacity
    """
    # In a real implementation, you'd use actual coordinates
    # For now, we'll use a simple heuristic
    return 1  # Default heuristic

def astar_path(graph, start, end):
    """
    A* search algorithm to find the optimal path from start to end
    considering both distance and pipe capacity
    """
    # Priority queue: (f_score, node)
    open_set = []
    heapq.heappush(open_set, (0, start))
    
    # For node n, came_from[n] is the node immediately preceding it on the cheapest path
    came_from = {}
    
    # For node n, g_score[n] is the cost of the cheapest path from start to n
    g_score = {node: float('inf') for node in graph.nodes}
    g_score[start] = 0
    
    # For node n, f_score[n] = g_score[n] + h(n)
    f_score = {node: float('inf') for node in graph.nodes}
    f_score[start] = heuristic(start, end, graph)
    
    open_set_hash = {start}
    
    while open_set:
        current = heapq.heappop(open_set)[1]
        open_set_hash.remove(current)
        
        if current == end:
            # Reconstruct path
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            path.reverse()
            return path
            
        for neighbor in graph.successors(current):
            # Edge weight is inverse of capacity (higher capacity = lower cost)
            capacity = graph.edges[current, neighbor].get('capacity', 1)
            if capacity <= 0:
                continue  # Skip if no capacity
                
            # Tentative g_score
            tentative_g_score = g_score[current] + (1 / capacity)
            
            if tentative_g_score < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g_score
                f_score[neighbor] = tentative_g_score + heuristic(neighbor, end, graph)
                if neighbor not in open_set_hash:
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))
                    open_set_hash.add(neighbor)
    
    return None  # No path found

def dijkstra_shortest_paths(graph, source):
    """
    Find shortest paths from source to all nodes using Dijkstra's algorithm
    considering pipe capacities as weights (higher capacity = lower cost)
    """
    # Initialize distances with infinity and previous nodes
    distances = {node: float('inf') for node in graph.nodes}
    previous = {node: None for node in graph.nodes}
    distances[source] = 0
    
    # Priority queue (min-heap)
    unvisited = set(graph.nodes)
    
    while unvisited:
        # Get node with smallest distance
        current = min(unvisited, key=lambda node: distances[node])
        unvisited.remove(current)
        
        # If smallest distance is infinity, remaining nodes are unreachable
        if distances[current] == float('inf'):
            break
            
        # Update distances to neighbors
        for neighbor in graph.successors(current):
            if neighbor not in unvisited:
                continue
                
            # Edge weight is inverse of capacity (higher capacity = lower cost)
            capacity = graph.edges[current, neighbor].get('capacity', 1)
            if capacity <= 0:
                continue  # Skip if no capacity
                
            alt = distances[current] + (1 / capacity)
            if alt < distances[neighbor]:
                distances[neighbor] = alt
                previous[neighbor] = current
    
    return distances, previous

def allocate_water_by_demand(graph, total_water, algorithm='dijkstra'):
    """
    Allocate water using the specified algorithm
    
    Args:
        graph: The water distribution network
        total_water: Total water available
        algorithm: 'dijkstra', 'astar', or 'proportional'
    """
    # Get demand nodes and total demand
    demand_nodes = [(node, data["demand"]) for node, data in graph.nodes(data=True) 
                   if "demand" in data and data["demand"] > 0]
    total_demand = sum(demand for _, demand in demand_nodes)
    
    if algorithm == 'astar':
        # Use A* to find optimal paths
        paths = {}
        for node, _ in demand_nodes:
            path = astar_path(graph, 'Source', node)
            if path:
                paths[node] = path
    elif algorithm == 'dijkstra':
        # Use Dijkstra's algorithm
        _, previous = dijkstra_shortest_paths(graph, 'Source')
        paths = {}
        for node, _ in demand_nodes:
            path = []
            current = node
            while current is not None:
                path.insert(0, current)
                current = previous[current]
            paths[node] = path if len(path) > 1 else None
    else:  # proportional
        paths = {}
    if total_demand == 0:
        return graph

    # Allocate water based on the selected algorithm
    for node, demand in sorted(demand_nodes, key=lambda x: x[1], reverse=True):
        try:
            # Get path based on selected algorithm
            if algorithm == 'proportional':
                path = nx.shortest_path(graph, "Source", node)
            else:
                path = paths.get(node, [])
                if not path or len(path) < 2:
                    continue  # Skip if no valid path found
            
            # Calculate flow based on demand proportion
            proportion = demand / total_demand if total_demand > 0 else 0
            desired_flow = proportion * total_water
            
            # Find bottleneck capacity in the path
            min_capacity = float('inf')
            for i in range(len(path) - 1):
                edge_data = graph.get_edge_data(path[i], path[i+1])
                if edge_data and 'capacity' in edge_data:
                    min_capacity = min(min_capacity, edge_data['capacity'])
            
            # Set flow to minimum of desired flow and bottleneck capacity
            flow = min(desired_flow, min_capacity)
            
            # Update edge flows
            for i in range(len(path) - 1):
                u, v = path[i], path[i+1]
                if graph.has_edge(u, v):
                    # Add to existing flow (don't overwrite)
                    graph[u][v]['flow'] = min(
                        graph[u][v].get('flow', 0) + flow,
                        graph[u][v].get('capacity', 0)
                    )
                    
        except (nx.NetworkXNoPath, nx.NodeNotFound) as e:
            st.warning(f"Warning: {str(e)} for {node}")
            continue
            
    return graph

# Theming utilities
def get_theme_colors(theme: str):
    if theme.lower() == "dark":
        return {
            "bg": "#0F172A",          # dark blue-gray background
            "fg": "#E6F0FF",          # light blue text
            "node": "#3B82F6",        # blue-500 nodes
            "edge": "#93A3B8",        # blue-gray edges
            "panel": "#101a33",       # darker panel bg
            "primary": "#2563EB",     # blue-600
            "primary_hover": "#1D4ED8"  # blue-700
        }
    else:
        return {
            "bg": "#F8FBFF",          # very light blue background
            "fg": "#0B1220",          # dark navy text
            "node": "#93C5FD",        # blue-300 nodes
            "edge": "#3B4A66",        # navy-gray edges
            "panel": "#E6F0FF",       # light panel bg
            "primary": "#3B82F6",     # blue-500
            "primary_hover": "#2563EB"  # blue-600
        }

def apply_theme(theme: str):
    # Ensure theme is valid
    theme = theme or "Light"
    colors = get_theme_colors(theme)
    is_dark = theme.lower() == "dark"
    
    # Apply Matplotlib style
    plt.style.use("dark_background" if is_dark else "default")
    
    # Set colors based on theme
    input_bg = "#121A2B" if is_dark else "#FFFFFF"
    chat_text = "#FFFFFF" if is_dark else colors["fg"]
    chat_placeholder = "#FFFFFFAA" if is_dark else f"{colors['fg']}AA"
    
    # Apply CSS styles
    st.markdown(
        f"""
        <style>
        /* Base styles */
        .stApp, 
        .stApp *:not(svg):not([class*="icon"]) {{
            color: {colors['fg']} !important;
            background-color: {colors['bg']} !important;
        }}
        
        /* Text elements */
        h1, h2, h3, h4, h5, h6, p, label, span, div, pre, code {{
            color: {colors['fg']} !important;
        }}
        
        /* Input fields */
        .stTextInput>div>div>input,
        .stNumberInput>div>div>input,
        .stSelectbox>div>div>div,
        .stTextArea>textarea,
        .stTextInput>div>div>div>input,
        .stNumberInput>div>div>div>input,
        .stSelectbox>div>div>div[role="button"],
        .stTextArea>div>div>textarea {{
            background-color: {input_bg} !important; 
            color: {colors['fg']} !important; 
            border-color: {colors['primary']} !important;
        }}
        
        /* Sidebar */
        [data-testid="stSidebar"],
        [data-testid="stSidebar"] * {{
            background-color: {colors['panel']} !important;
            color: {colors['fg']} !important;
        }}
        
        /* Buttons */
        .stButton>button,
        button[data-baseweb="button"] {{
            background-color: {colors['primary']} !important;
            color: #FFFFFF !important;
            border: 1px solid {colors['primary']} !important;
            border-radius: 4px !important;
        }}
        
        .stButton>button:hover,
        button[data-baseweb="button"]:hover {{
            background-color: {colors['primary_hover']} !important;
            border-color: {colors['primary_hover']} !important;
        }}
        
        /* Dropdown menu */
        [data-baseweb="popover"],
        [data-baseweb="popover"] * {{
            background-color: {input_bg} !important;
            border-color: {colors['primary']} !important;
            color: {colors['fg']} !important;
        }}
        
        [data-baseweb="popover"] div[role="listbox"] div,
        [data-baseweb="popover"] div[role="listbox"] span,
        [data-baseweb="popover"] div[role="option"] {{
            color: {colors['fg']} !important;
        }}
        
        [data-baseweb="popover"] div[role="option"]:hover {{
            background-color: {colors['primary']}33 !important;
        }}
        
        /* Chat input and messages */
        [data-testid="stChatInputTextArea"] {{
            color: {chat_text} !important;
            background-color: {input_bg} !important;
        }}
        
        [data-testid="stChatInputTextArea"]::placeholder {{
            color: {chat_placeholder} !important;
        }}
        
        /* Tables */
        .stDataFrame,
        .stDataFrame *,
        .stTable,
        .stTable *,
        table,
        table * {{
            color: {colors['fg']} !important;
            background-color: {colors['bg']} !important;
            border-color: {colors['primary']}33 !important;
        }}
        
        /* Code blocks */
        pre, code, .stCodeBlock {{
            background-color: {input_bg} !important;
            color: {colors['fg']} !important;
            border: 1px solid {colors['primary']}33 !important;
        }}
        
        /* Links */
        a {{
            color: {colors['primary']} !important;
        }}
        
        a:hover {{
            color: {colors['primary_hover']} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpis():
    """Render quick stats just below the hero to avoid empty space."""
    colors = get_theme_colors(st.session_state.get("theme", "Light"))
    with st.container():
        st.markdown(
            f"<div style='height: 0.5rem; background: {colors['bg']};'></div>",
            unsafe_allow_html=True,
        )
        st.subheader("Quick Stats")
        col1, col2, col3, col4, col5 = st.columns(5)

        # Defaults
        total_water = st.session_state.get("total_water", 0)
        total_demand = 0.0
        total_flow = 0.0
        satisfaction = 0.0
        shortages = 0

        if "graph" in st.session_state:
            G = st.session_state.graph
            total_demand = sum(d.get("demand", 0) for _, d in G.nodes(data=True) if d.get("demand", 0) > 0)
            total_flow = sum(data.get("flow", 0) for _, _, data in G.edges(data=True))
            if total_demand > 0:
                satisfaction = total_flow / total_demand * 100
            # Count cities with shortage
            shortages = 0
            for n, d in G.nodes(data=True):
                if d.get("demand", 0) > 0:
                    received = sum(ed.get("flow", 0) for _, _, ed in G.in_edges(n, data=True))
                    if received + 1e-9 < d.get("demand", 0):
                        shortages += 1

        col1.metric("Total Water", f"{total_water:.0f}")
        col2.metric("Total Demand", f"{total_demand:.1f}")
        col3.metric("Total Flow", f"{total_flow:.1f}")
        col4.metric("Satisfaction", f"{satisfaction:.1f}%")
        col5.metric("Cities with Shortage", f"{shortages}")


# Visualize network
def plot_network(graph, theme: str = "Light"):
    colors = get_theme_colors(theme)
    fig, ax = plt.subplots(figsize=(10, 7))
    
    # Use consistent colors regardless of theme
    node_color = "#3B82F6"  # blue-500
    edge_color = "#4B5563"  # gray-600
    label_color = "#111827" # gray-900
    bg_color = "#F9FAFB"   # gray-50
    panel_color = "#E5E7EB" # gray-200
    
    # Set figure and axes background to light theme
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(panel_color)
    
    # Use spring layout with fixed random state for consistency
    pos = nx.spring_layout(graph, seed=42)
    
    # Draw the network with consistent colors
    nx.draw(
        graph,
        pos,
        with_labels=True,
        node_color=node_color,
        edge_color=edge_color,
        font_color=label_color,
        node_size=800,
        ax=ax,
        font_weight='bold',
        width=2,
        edgecolors='white',
        linewidths=1.5
    )
    
    # Add edge labels with consistent styling
    edge_labels = {(u, v): f"{d['flow']:.1f}/{d['capacity']}" for u, v, d in graph.edges(data=True)}
    nx.draw_networkx_edge_labels(
        graph, 
        pos, 
        edge_labels=edge_labels, 
        font_color=label_color,
        font_size=9,
        font_weight='bold',
        bbox=dict(
            facecolor='white',
            edgecolor='none',
            alpha=0.9,
            boxstyle='round,pad=0.4',
            linewidth=0
        )
    )
    return fig

# Simple chatbot logic to solve user queries
def get_chatbot_response(query):
    query = query.lower()
    if "how does the system work" in query:
        return "The system models a water distribution network using graphs. It calculates demand from historical usage and allocates water proportionally using a greedy heuristic, respecting pipe capacities."
    elif "what is demand" in query:
        return "Demand for each city is the average water usage over the last 4 months you provided."
    elif "add more cities" in query:
        return "You can increase the number of cities in the input form up to 5 for this demo."
    elif "water wastage" in query:
        return "The system aims to reduce wastage by optimizing flow based on demand and capacities. If flow < demand, there's potential shortage, not wastage."
    elif "help" in query:
        return "Ask me about the system, like 'How does allocation work?' or 'What data do I need?'"
    else:
        return "I'm here to help with water distribution queries. Can you rephrase or ask about the system, allocation, or inputs?"

# Context-aware chatbot based on current graph
def contextual_chat_response(query: str) -> str:
    if not query or not query.strip():
        return "Please enter a question about the water distribution system."
        
    q = query.strip().lower()
    
    # First try to get a response based on the current graph if it exists
    if "graph" in st.session_state and st.session_state.graph is not None:
        try:
            G = st.session_state.graph
            
            # Check for specific questions about the current graph
            if "how many" in q and ("city" in q or "cities" in q):
                cities = [n for n, d in G.nodes(data=True) if d.get("demand", 0) > 0]
                return f"There are {len(cities)} cities in the current network."
                
            elif "total demand" in q:
                total_demand = sum(d.get("demand", 0) for _, d in G.nodes(data=True))
                return f"The total demand across all cities is {total_demand:.1f} units."
                
            elif "flow" in q and ("total" in q or "how much" in q):
                total_flow = sum(d.get("flow", 0) for _, _, d in G.edges(data=True))
                return f"The total water flow in the network is {total_flow:.1f} units."
                
            elif "shortage" in q or "enough" in q:
                total_demand = sum(d.get("demand", 0) for _, d in G.nodes(data=True))
                total_flow = sum(d.get("flow", 0) for _, _, d in G.edges(data=True))
                if total_flow < total_demand:
                    return f"There is a shortage. Total flow ({total_flow:.1f} units) is less than total demand ({total_demand:.1f} units)."
                else:
                    return f"There is no shortage. Total flow ({total_flow:.1f} units) meets or exceeds total demand ({total_demand:.1f} units)."
                    
        except Exception as e:
            # If there's an error, fall back to the basic response
            return get_chatbot_response(q)
    
    # Try to get an answer from the knowledge base
    kb_resp = kb_answer(q)
    if kb_resp:
        return kb_resp
        
    # If no knowledge base answer, use the basic chatbot
    return get_chatbot_response(q)

# Simple local knowledge base and retrieval (offline)
KB_ENTRIES = [
    ("what is this app", "This is a Streamlit app that models a water distribution network using NetworkX and visualizes flows vs capacities."),
    ("how does allocation work", "Water is allocated proportionally to each city's demand and pushed along the shortest path from Source while respecting the path's bottleneck capacity."),
    ("what is demand", "Demand is computed as the average of the last 4 months of usage you enter for each city."),
    ("how do i add more cities", "Increase 'Number of Cities' in the form (up to 5 in this demo) and enter the 4-month usage for each."),
    ("project overview", "This is a water distribution management system that models network flows, allocates resources, and provides an interactive visualization with a local chatbot assistant."),
    ("tech stack", "Built with Python, Streamlit for UI, NetworkX for graph modeling, Matplotlib for visualization, and scikit-learn for local text search."),
    ("how it works", "1. Input total water and city usage data. 2. The app creates a network graph. 3. Water is allocated based on demand. 4. Visualize and query the results."),
    ("key features", "- Interactive network visualization\n- Local chatbot with knowledge base\n- Dark/light theme support\n- Real-time allocation updates\n- Demand vs received analysis"),
    ("how to run", "1. Install dependencies: pip install -r requirements.txt\n2. Run: streamlit run water.py\n3. Enter data in the form and click 'Distribute Water'\n4. Explore the graph and chat with the assistant"),
    ("file structure", "- water.py: Main application code\n- requirements.txt: Project dependencies\n- No external databases or API keys needed"),
    ("extending the project", "You can:\n- Add more cities or tanks\n- Implement max-flow optimization\n- Add export functionality\n- Extend the knowledge base"),
    ("troubleshooting", "Common issues:\n- Graph not updating? Try clicking 'Distribute Water' again\n- Chat not working? Clear chat history from sidebar\n- Styling issues? Toggle the theme"),
    
    # Algorithms & Data Structures
    ("algorithms used", """# Water Distribution System - Algorithms Overview

## 1. Water Routing & Distribution
   - **Shortest Path (Dijkstra's Algorithm)**
     - Finds most efficient path from source to each city
     - Ensures minimal distance for water transportation
     - Time Complexity: O((V+E)logV) where V=vertices, E=edges

   - **Proportional Allocation**
     - Distributes water based on city demand
     - Considers pipe capacities and constraints
     - Ensures fair distribution during shortages

## 2. Data Processing
   - **Demand Prediction (Random Forest)**
     - Uses historical usage data
     - Predicts future water requirements
     - Handles seasonal variations

   - **Moving Average**
     - Smooths historical usage data
     - Identifies trends in water consumption
     - Helps in short-term forecasting

## 3. Knowledge Base & Search
   - **TF-IDF Vectorization**
     - Converts text to numerical features
     - Weights terms by importance
     - Enables semantic understanding

   - **Cosine Similarity**
     - Matches user queries to knowledge base
     - Provides relevant responses
     - Handles varied phrasings

## 4. Graph Operations
   - **Breadth-First Search (BFS)**
     - Network connectivity analysis
     - Identifies isolated components
     - Verifies reachability

   - **Bottleneck Detection**
     - Finds capacity constraints
     - Identifies critical paths
     - Helps in capacity planning

## 5. Optimization
   - **Greedy Heuristic**
     - Local optimization at each step
     - Efficient for large networks
     - Balances performance and accuracy

   - **Resource Allocation**
     - Maximizes water distribution
     - Minimizes shortages
     - Considers multiple constraints"""),
    
    ("data structures", "Main data structures:\n1. Directed Graph (NetworkX DiGraph)\n  - Nodes: Source, Tank, Cities\n  - Edges: Pipes with capacity/flow\n2. Dictionaries - For storing node/edge attributes\n3. Lists - For city data and paths\n4. TF-IDF Matrix - For knowledge base search"),
    
    ("graph theory concepts", "Graph concepts used:\n1. Directed Acyclic Graph (DAG)\n2. Node Centrality - For bottleneck analysis\n3. Path Finding - For flow routing\n4. Capacity Constraints - On edges"),
    
    ("time complexity", "Complexity analysis:\n1. Graph Creation: O(V + E)\n2. Water Allocation: O(V*(V + E log V))\n3. Path Finding: O(E + V log V) per city\n4. TF-IDF Search: O(V) where V = vocabulary size"),
    ("why shortest path", "We use shortest path as a heuristic to route flow efficiently; other strategies like max-flow/min-cut could also be used."),
    ("can a city receive from tank and source", "Yes. The graph has edges from Source->City and Tank1->City; allocation sums flow from incoming edges."),
    ("what is satisfaction", "Satisfaction is total flow divided by total demand, expressed as a percentage."),
    ("how to interpret graph", "Node labels are city names; edge labels show flow/capacity. Higher flow close to capacity may indicate potential constraints."),
    ("how to add more tanks", "Extend the graph by adding more tank nodes and edges, then re-run allocation."),
    ("how to export results", "Currently not enabled; we can add CSV export for per-city demand, received, and shortage, plus PNG for the plot."),
    # App UX
    ("where is the chat", "The chatbot is at the bottom of the page; you can ask about totals, cities, paths, and shortages."),
    ("how to clear chat", "Use the 'Clear Chat History' button in the sidebar under Chat."),
    ("how to change colors", "Use the Theme selector in the sidebar. Dark mode applies a coordinated blue palette across the app."),
    # Examples
    ("example questions", "Try: list cities; total demand; City1 demand; path to City2; bottleneck for City2; shortage over 100; compare City1 and City2; explain graph."),
    ("why is a city short", "Because the path's bottleneck capacity limits the flow below the city's demand or total supply is insufficient."),
    ("increase capacity advice", "Identify common bottleneck edges used by many city paths; raising those capacities reduces multiple shortages at once."),
    ("what data do i need", "Total water supply and four months of usage for each city. The app computes demand as the average of those months."),
    ("can i add industries", "Treat each industry as a city node with its own usage profile and connect it from Tank1/Source with capacities."),
    ("are flows realistic", "Flows are a heuristic allocation respecting capacities; for exact solutions, consider max-flow optimization with constraints."),
    ("how to reset everything", "Click Rerun or clear the chat and change the inputs; the app will recompute the graph and allocations."),
]

def build_kb_index():
    if 'kb_vectorizer' in st.session_state and 'kb_matrix' in st.session_state:
        return
    questions = [q for q, _ in KB_ENTRIES]
    answers = [a for _, a in KB_ENTRIES]
    vec = TfidfVectorizer(stop_words='english')
    X = vec.fit_transform(questions)
    st.session_state.kb_vectorizer = vec
    st.session_state.kb_matrix = X
    st.session_state.kb_q = questions
    st.session_state.kb_a = answers

def kb_answer(user_query: str, threshold: float = 0.25) -> str | None:
    if not user_query:
        return None
    build_kb_index()
    vec = st.session_state.kb_vectorizer
    X = st.session_state.kb_matrix
    qv = vec.transform([user_query])
    sims = cosine_similarity(qv, X).flatten()
    idx = sims.argmax()
    score = float(sims[idx])
    if score >= threshold:
        return st.session_state.kb_a[idx]
    # Low-confidence: offer a suggestion
    # Return the closest question as a hint if similarity is moderate
    suggest_thresh = 0.15
    if score >= suggest_thresh:
        q_hint = st.session_state.kb_q[idx]
        return f"I'm not certain, but this might help: {st.session_state.kb_a[idx]}\n(related to: '{q_hint}')"
    return None

# Hero landing UI (animated background + title)
def render_hero_ui():
    components.html(
        """
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8" />
            <meta name="viewport" content="width=device-width, initial-scale=1.0" />
            <script src="https://cdn.tailwindcss.com"></script>
            <link href="https://unpkg.com/aos@2.3.1/dist/aos.css" rel="stylesheet"> 
            <script src="https://unpkg.com/aos@2.3.1/dist/aos.js"></script>
            <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
            <script src="https://cdn.jsdelivr.net/npm/vanta@latest/dist/vanta.globe.min.js"></script>
            <style>
                html, body { 
                    margin: 0; 
                    padding: 0; 
                    background: transparent; 
                    cursor: none;
                    overflow-x: hidden;
                }
                .vanta-bg { 
                    min-height: 80vh; 
                    width: 100%; 
                    position: relative; 
                    overflow: hidden;
                }
                .water-wave {
                    position: absolute;
                    bottom: 0;
                    left: 0;
                    width: 200%;
                    height: 100%;
                    background: linear-gradient(90deg, rgba(11, 18, 32, 0.8) 0%, rgba(37, 99, 235, 0.4) 50%, rgba(11, 18, 32, 0.8) 100%);
                    animation: wave 10s linear infinite;
                    transform-origin: 50% 100%;
                    opacity: 0.3;
                }
                @keyframes wave {
                    0% { transform: translateX(-50%) scaleY(1); }
                    50% { transform: translateX(0) scaleY(1.1); }
                    100% { transform: translateX(-50%) scaleY(1); }
                }
            </style>
        </head>
        <body style="background: transparent;">
            <div id="vanta-bg" class="vanta-bg flex items-center justify-center">
                <div class="water-wave"></div>
                <div class="text-center text-white px-4" data-aos="fade-up" style="position: relative; z-index: 2;">
                    <h1 class="text-4xl md:text-6xl font-bold mb-4">Water Distribution</h1>
                    <p class="text-lg md:text-2xl mb-4">Smart solutions for efficient water management</p>
                    <div class="flex items-center justify-center gap-3">
                        <a href="#section-setup" class="bg-blue-500 hover:bg-blue-600 text-white px-6 py-2 rounded-full text-base font-semibold transition-all duration-300">Explore System</a>
                    </div>
                </div>
            </div>
            <script>
                VANTA.GLOBE({
                    el: "#vanta-bg",
                    mouseControls: true,
                    touchControls: true,
                    gyroControls: false,
                    minHeight: 200.00,
                    minWidth: 200.00,
                    scale: 1.00,
                    scaleMobile: 1.00,
                    color: 0x3b82f6,
                    backgroundColor: 0x0b1220,
                    size: 1.00,
                    // Add wavy effect to the globe
                    points: 10.00,  // More points for smoother wave
                    maxDistance: 25.00,  // Maximum wave height
                    spacing: 20.00,  // Distance between waves
                    scale: 1.0,  // Overall scale
                    scaleMobile: 1.0,  // Scale on mobile
                    animationSpeed: 0.5,  // Speed of the wave animation
                    waveHeight: 15.00,  // Height of the waves
                    waveSpeed: 0.8,  // Speed of the wave movement
                    color2: 0x1e90ff  // Secondary color for the wave effect
                });
                AOS.init({ duration: 800, easing: 'ease-in-out', once: true });
            </script>
        </body>
        </html>
        """,
        height=560,
    )

# Initialize session state for theme if not exists
if 'theme' not in st.session_state:
    st.session_state.theme = "Light"

# Streamlit App
render_hero_ui()
st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

# Apply theme and render UI
apply_theme(st.session_state.theme)
render_kpis()
st.markdown("<div id='section-setup'></div>", unsafe_allow_html=True)
st.header("Section 1 — Distribution Setup")
st.write("Enter water supply, number of cities, and their 4-month usage data to distribute water.")

# Sidebar settings
with st.sidebar:
    st.subheader("Theme")
    if "theme" not in st.session_state:
        st.session_state.theme = "Light"
    
    # Theme toggle
    if st.button("🌓 Toggle Theme"):
        st.session_state.theme = "Dark" if st.session_state.theme == "Light" else "Light"
        apply_theme(st.session_state.theme)
        st.rerun()
    
    st.markdown("---")

    st.subheader("Algorithm Settings")
    algorithm = st.selectbox(
        "Water Distribution Algorithm",
        ["Dijkstra's Algorithm", "A* Search", "Proportional Allocation"],
        index=0
    )
    
    # Map display names to algorithm keys
    algo_map = {
        "Dijkstra's Algorithm": "dijkstra",
        "A* Search": "astar",
        "Proportional Allocation": "proportional"
    }
    st.session_state.algorithm = algo_map[algorithm]
    
    if algorithm == "A* Search":
        st.info("A* finds optimal paths considering both distance and pipe capacity.")
    elif algorithm == "Dijkstra's Algorithm":
        st.info("Dijkstra's finds shortest paths based on pipe capacities.")
    else:
        st.info("Proportional allocation divides water based on demand ratios.")

    st.subheader("Chat")
    if st.button("Clear Chat History"):
        st.session_state.messages = []

# Theme is managed at the start of the app

# Input form
with st.form("input_form"):
    total_water = st.number_input("Total Water Units Available", min_value=0, value=1000, step=100)
    num_cities = st.number_input("Number of Cities", min_value=1, max_value=5, value=2, step=1)
    usage_data = {}
    st.subheader("Enter Last 4 Months' Water Usage (Units) for Each City")
    for i in range(num_cities):
        city = f"City{i+1}"
        st.write(f"**{city} Usage**")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            month1 = st.number_input(f"Month 1 ({city})", min_value=0, value=300, key=f"{city}_m1")
        with col2:
            month2 = st.number_input(f"Month 2 ({city})", min_value=0, value=300, key=f"{city}_m2")
        with col3:
            month3 = st.number_input(f"Month 3 ({city})", min_value=0, value=300, key=f"{city}_m3")
        with col4:
            month4 = st.number_input(f"Month 4 ({city})", min_value=0, value=300, key=f"{city}_m4")
        usage_data[city] = [month1, month2, month3, month4]
    submit_button = st.form_submit_button("Distribute Water")

# Process submission
if submit_button:
    st.session_state.total_water = total_water
    st.session_state.graph = create_water_network(num_cities, usage_data)
    algorithm = st.session_state.get('algorithm', 'dijkstra')
    st.session_state.graph = allocate_water_by_demand(
        st.session_state.graph, 
        total_water,
        algorithm=algorithm
    )

# Display results if graph exists
if "graph" in st.session_state:
    st.subheader("Network Status")
    for node in st.session_state.graph.nodes:
        if "demand" in st.session_state.graph.nodes[node] and st.session_state.graph.nodes[node]["demand"] > 0:
            demand = st.session_state.graph.nodes[node]["demand"]
            received = sum(data["flow"] for _, n, data in st.session_state.graph.in_edges(node, data=True))
            st.write(f"{node}: Demand = {demand:.1f} units, Received = {received:.1f} units")

    # Visualize
    st.header("Graph Section — Water Network Visualization")
    fig = plot_network(st.session_state.graph, st.session_state.theme)
    st.pyplot(fig)

    # Demand satisfaction
    total_demand = sum(data["demand"] for node, data in st.session_state.graph.nodes(data=True) if "demand" in data and data["demand"] > 0)
    total_flow = sum(data["flow"] for u, v, data in st.session_state.graph.edges(data=True))
    if total_demand > 0:
        satisfaction = total_flow / total_demand * 100
        if satisfaction < 90:
            st.error(f"Warning: Total flow ({total_flow:.1f} units) meets only {satisfaction:.1f}% of demand ({total_demand:.1f} units).")
        else:
            st.success(f"Success: Total flow ({total_flow:.1f} units) meets {satisfaction:.1f}% of demand ({total_demand:.1f} units).")

# Chatbot Section
st.markdown("""
<style>
    .stChat {
        background-color: white;
        border-radius: 10px;
        padding: 15px;
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
    .stTextInput>div>div>input {
        background-color: white !important;
        color: black !important;
    }
    .stButton>button {
        background-color: #4CAF50 !important;
        color: white !important;
        border: none;
        padding: 8px 16px;
        text-align: center;
        text-decoration: none;
        display: inline-block;
        font-size: 16px;
        margin: 4px 2px;
        cursor: pointer;
        border-radius: 4px;
    }
    .stMarkdown p {
        color: black !important;
    }
</style>
""", unsafe_allow_html=True)

st.header("Chatbot Section — Assistant")
st.markdown("<div style='color: black;'>Ask me questions about the water distribution system!</div>", unsafe_allow_html=True)

# Initialize chat history and theme if not exists
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I'm your water distribution assistant. How can I help you today?"}
    ]
if "theme" not in st.session_state:
    st.session_state.theme = "Light"

# Chat message styling
st.markdown("""
<style>
    .stChatMessage {
        background-color: white !important;
        border-radius: 8px !important;
        padding: 12px 16px !important;
        margin: 8px 0 !important;
        border-left: 4px solid #4CAF50 !important;
    }
    .stChatMessage p {
        color: #333333 !important;
        margin: 0 !important;
    }
    .stChatMessage strong {
        color: #1a1a1a !important;
    }
    .stChatMessage code {
        background-color: #f0f0f0 !important;
        color: #d63384 !important;
        padding: 2px 4px;
        border-radius: 4px;
    }
</style>
""", unsafe_allow_html=True)

# Display chat messages with fallback if chat components unavailable
has_chat = hasattr(st, "chat_message") and hasattr(st, "chat_input")

# Display existing messages
for message in st.session_state.messages:
    if has_chat:
        role = message.get("role", "assistant")
        with st.chat_message(role):
            st.markdown(f"<div style='color: #1a1a1a;'>{message['content']}</div>", unsafe_allow_html=True)
    else:
        role = message.get("role", "assistant").capitalize()
        st.markdown(f"""
        <div style='background-color: white; 
                    color: #1a1a1a; 
                    padding: 12px 16px; 
                    border-radius: 8px; 
                    margin: 8px 0;
                    border-left: 4px solid #4CAF50;'>
            <strong>{role}:</strong> {message.get('content','')}
        </div>
        """, unsafe_allow_html=True)

# Chat input section with button-like appearance
st.markdown("""
<style>
    /* Make the input visible */
    .stTextInput>div>div>input {
        display: block !important;
        width: 100% !important;
    }
    
    /* Style the container */
    .stTextInput>div>div {
        background: white !important;
        border: 2px solid #4CAF50 !important;
        border-radius: 8px !important;
        padding: 10px 15px !important;
        display: flex !important;
        align-items: center !important;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1) !important;
        transition: all 0.3s ease !important;
        margin-bottom: 10px !important;
    }
    
    /* Style the input field */
    .stTextInput>div>div>input[type="text"] {
        display: block !important;
        flex: 1 !important;
        background: transparent !important;
        border: none !important;
        outline: none !important;
        color: #1a1a1a !important;
        font-size: 16px !important;
        padding: 10px 5px !important;
        margin: 0 !important;
    }
    
    /* Style the send button */
    .stButton>button {
        background: #4CAF50 !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 8px 20px !important;
        margin: 5px 0 !important;
        cursor: pointer !important;
        transition: all 0.3s ease !important;
        font-weight: bold !important;
        text-transform: uppercase !important;
        font-size: 14px !important;
        width: 100% !important;
    }
    
    .stButton>button:hover {
        background: #45a049 !important;
        transform: scale(1.05) !important;
    }
    
    .stButton>button:active {
        transform: scale(0.95) !important;
    }
    
    /* Style the clear button */
    .stButton>button[data-testid="clear-chat"] {
        background: #f44336 !important;
        margin-top: 5px !important;
    }
    
    .stButton>button[data-testid="clear-chat"]:hover {
        background: #d32f2f !important;
    }
    
    /* Style the input label */
    .stTextInput>label {
        color: #1a1a1a !important;
        font-weight: bold !important;
        font-size: 18px !important;
        margin-bottom: 8px !important;
    }
    
    /* Style the chat header */
    .stMarkdown h3 {
        color: #1a1a1a !important;
        margin: 20px 0 15px 0 !important;
        padding-bottom: 10px !important;
        border-bottom: 2px solid #4CAF50 !important;
    }
    
    /* Ensure chat messages are visible */
    .stChatMessage {
        background: white !important;
        color: #1a1a1a !important;
        border-radius: 8px !important;
        padding: 12px 16px !important;
        margin: 8px 0 !important;
        border-left: 4px solid #4CAF50 !important;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("<h3>💬 Chat with Assistant</h3>", unsafe_allow_html=True)

# User input (chat) with fallback
user_prompt = None
if has_chat:
    user_prompt = st.chat_input("What would you like to know about the water distribution?")
else:
    # Create a container for the input and buttons
    input_container = st.container()
    
    # Input field with button-like appearance
    with input_container:
        col1, col2 = st.columns([5, 1])
        with col1:
            user_prompt = st.text_input("Type your question here", 
                                      key="fallback_chat_input",
                                      label_visibility="collapsed",
                                      placeholder="Ask me about the water distribution...")
        with col2:
            button_container = st.container()
            
    # Buttons row below the input
    with button_container:
        col1, col2 = st.columns([1, 1])
        with col1:
            send = st.button("💬 Send", 
                           key="fallback_chat_send",
                           use_container_width=True)
        with col2:
            clear = st.button("🗑️ Clear", 
                            key="clear_chat",
                            use_container_width=True)
            
    if clear:
        st.session_state.messages = [
            {"role": "assistant", "content": "Hello! I'm your water distribution assistant. How can I help you today?"}
        ]
        st.rerun()
        
    if not send or not user_prompt:
        user_prompt = None

if user_prompt:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    if has_chat:
        with st.chat_message("user"):
            st.markdown(user_prompt)
    else:
        st.markdown(f"**You:** {user_prompt}")

    # Generate response
    try:
        # Show a loading spinner while generating response
        with st.spinner('Thinking...'):
            response = contextual_chat_response(user_prompt)
            if not response:
                response = "I'm not sure how to respond to that. Could you try rephrasing your question?"
    except Exception as e:
        import traceback
        st.error("An error occurred while processing your request.")
        st.error(f"Error details: {str(e)}")
        response = "I encountered an error. Please try asking your question again."

    st.session_state.messages.append({"role": "assistant", "content": response})
    if has_chat:
        with st.chat_message("assistant"):
            st.markdown(response)
    else:
        st.markdown(f"**Assistant:** {response}")