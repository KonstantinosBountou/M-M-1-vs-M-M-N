# mm1_mmn_comparison_gui_fixed.py
# ---------------------------------------------------------
# GUI for Comparing M/M/1 (Replication) and M/M/N (Single Run)
# FIXED: Resolves 'int' object does not support the context manager protocol error in dpg.add_table_row.
# ---------------------------------------------------------
import queue
import numpy as np
import dearpygui.dearpygui as dpg
from enum import Enum
from math import factorial

# --- Global TAGs for GUI elements ---
# Inputs
TAG_LAMBDA = "lambda_rate"
TAG_MU = "mu_rate"
TAG_CUSTOMERS = "customer_count"
TAG_REPS = "replications"
TAG_WARMUP = "warmup"
TAG_SERVERS = "servers"
TAG_MAX_QUEUE = "max_queue"

# M/M/1 Results
TAG_MM1_SIM_LQ = "mm1_sim_lq"
TAG_MM1_SIM_WQ = "mm1_sim_wq"
TAG_MM1_SIM_UTIL = "mm1_sim_util"
TAG_MM1_THR_LQ = "mm1_thr_lq"
TAG_MM1_THR_WQ = "mm1_thr_wq"
TAG_MM1_THR_UTIL = "mm1_thr_util"

# M/M/N Results
TAG_MMN_SIM_LQ = "mmn_sim_lq"
TAG_MMN_SIM_WQ = "mmn_sim_wq"
TAG_MMN_SIM_UTIL = "mmn_sim_util"
TAG_MMN_THR_LQ = "mmn_thr_lq"
TAG_MMN_THR_WQ = "mmn_thr_wq"
TAG_MMN_THR_UTIL = "mmn_thr_util"

# Plotting
TAG_PLOT_GROUP = "plot_group"
TAG_LOG = "log"
TAG_TABLE = "comparison_table" # New tag for the table itself

# --- Common Helper Functions ---
def log(msg):
    """Append message to the log widget."""
    try:
        current_log = dpg.get_value(TAG_LOG)
        dpg.set_value(TAG_LOG, current_log + msg + "\n")
    except Exception:
        print(msg)

# -------------------------------
# CORE SIMULATION LOGIC (M/M/1 Replication)
# -------------------------------
def run_mm1_sim(lam, mu, N, warm, reps):
    Wq_reps = []
    util_reps = []
    last_queue_curve = ([], [])

    for r in range(reps):
        inter = np.random.exponential(1/lam, N)
        serv = np.random.exponential(1/mu, N)
        arr = np.zeros(N)
        start = np.zeros(N)
        finis = np.zeros(N)
        wait = np.zeros(N)

        arr[0] = inter[0] # Arrival after first inter-arrival
        start[0] = arr[0]
        finis[0] = start[0] + serv[0]
        wait[0] = 0

        for i in range(1, N):
            arr[i] = arr[i-1] + inter[i-1]
            start[i] = max(arr[i], finis[i-1])
            finis[i] = start[i] + serv[i]
            wait[i] = start[i] - arr[i]

        # Discard warm-up
        wait2 = wait[warm:]
        Wq_reps.append(np.mean(wait2))
        sim_time = finis[-1]
        busy = np.sum(serv)
        util_reps.append(busy / sim_time)

        # Last replication plot data (Queue size at arrival index)
        if r == reps - 1:
            xs = list(range(warm, N))
            ys = []
            for i in range(warm, N):
                # Queue size = Total in system at arr[i] - 1 (server)
                q_len = np.sum((arr <= arr[i]) & (finis > arr[i]))
                ys.append(max(0, q_len - 1))
            last_queue_curve = (xs, ys)

    avg_wq = np.mean(Wq_reps)
    avg_lq = lam * avg_wq # Little's Law for Lq
    avg_util = np.mean(util_reps)

    return avg_lq, avg_wq, avg_util, last_queue_curve

# -------------------------------
# CORE SIMULATION LOGIC (M/M/N Single Run)
# -------------------------------
def run_mmn_sim(lam, mu, N, servers, max_q):
    
    # Internal variables reset for single run
    event_pq = queue.PriorityQueue()
    waiting_queue = queue.Queue()
    window_is_idle = [True] * servers
    window_last_start_time = [0.0] * servers
    window_service_time = [0.0] * servers
    
    served_customer_count = 0
    total_wait_time = 0.0
    simulation_time = 0.0
    last_event_time = 0.0
    wait_queue_time_accumulator = 0.0
    customer_arrival_times = {}
    customer_finish_times = {}
    
    # 1. Initialize Arrivals
    current_time = 0.0
    for cid in range(1, N + 1):
        inter_arrival = np.random.exponential(1/lam) if lam > 0 else 0.0
        current_time += inter_arrival
        event_pq.put(Event(cid, -1, EventType.ARRIVAL, current_time, current_time))
        customer_arrival_times[cid] = current_time

    # 2. Event Loop
    while not event_pq.empty():
        current_event = event_pq.get()
        last_event_time = simulation_time
        simulation_time = current_event.end_time
        
        wait_queue_time_accumulator += waiting_queue.qsize() * (simulation_time - last_event_time)
        cid = current_event.customer_id
        arrival_time_of_cid = current_event.begin_time

        if current_event.type == EventType.ARRIVAL:
            idle = next((i for i, is_idle in enumerate(window_is_idle) if is_idle), -1)
            
            if idle != -1:
                event_pq.put(Event(cid, idle, EventType.START, arrival_time_of_cid, simulation_time))
            elif waiting_queue.qsize() < max_q:
                waiting_queue.put(current_event)
            else:
                # Customer leaves (queue full) - does not affect totals
                pass

        elif current_event.type == EventType.START:
            w = current_event.window
            window_is_idle[w] = False
            window_last_start_time[w] = simulation_time
            service_time = np.random.exponential(1/mu) if mu > 0 else 0.0
            event_pq.put(Event(cid, w, EventType.DEPART, arrival_time_of_cid, simulation_time + service_time))

        elif current_event.type == EventType.DEPART:
            w = current_event.window
            customer_finish_times[cid] = simulation_time
            total_wait_time += (simulation_time - arrival_time_of_cid)
            served_customer_count += 1
            window_service_time[w] += (simulation_time - window_last_start_time[w])
            
            if waiting_queue.empty():
                window_is_idle[w] = True
            else:
                nxt = waiting_queue.get()
                event_pq.put(Event(nxt.customer_id, w, EventType.START, nxt.begin_time, simulation_time))

    # 3. Calculate Results
    if simulation_time > 0:
        sim_lq = wait_queue_time_accumulator / simulation_time
        sim_util = (sum(window_service_time) / servers) / simulation_time
    else:
        sim_lq = 0.0
        sim_util = 0.0
        
    sim_wq = total_wait_time / served_customer_count if served_customer_count > 0 else 0.0

    # 4. Get Plot Data (Queue size by Customer Index)
    xs = [] 
    ys = [] 
    
    # Create sorted lists of times for easy indexing
    arr_times_list = [customer_arrival_times.get(cid) for cid in range(1, N + 1) if customer_arrival_times.get(cid) is not None]
    fin_times_dict = customer_finish_times # Dictionary for quick lookup
    
    # Iterate over all ARRIVED customers
    for i in range(len(arr_times_list)):
        cid = i + 1
        t_arr = arr_times_list[i]
        
        total_in_system = 0
        
        # Check all customers (1 to N) to see who is in the system at t_arr
        for j in range(1, N + 1):
            arr_j = customer_arrival_times.get(j)
            fin_j = fin_times_dict.get(j)
            
            if arr_j is None: continue
                
            is_arrived = (arr_j <= t_arr)
            is_not_finished = (fin_j is None) or (fin_j > t_arr)
            
            if is_arrived and is_not_finished:
                total_in_system += 1

        # Queue size = Total in system - min(Total in system, Servers)
        q_size = max(0, total_in_system - servers)
        
        xs.append(cid)
        ys.append(q_size)

    return sim_lq, sim_wq, sim_util, (xs, ys)

# -------------------------------
# CORE THEORY LOGIC (Shared)
# -------------------------------
def mmn_theory(lambda_rate, mu_rate, servers):
    """Calculates theoretical M/M/N performance metrics."""
    lam = lambda_rate
    mu = mu_rate
    s = servers
    
    if lam >= s * mu:
        return float('inf'), float('inf'), float('inf'), float('inf') * 100

    rho = lam / (s * mu) # Traffic intensity per server
    
    # P0 (Probability of 0 customers in the system)
    sum_terms = sum([(lam / mu)**k / factorial(k) for k in range(s)])
    last_term = ((lam / mu)**s / factorial(s)) * (s * mu) / (s * mu - lam) 
    P0 = 1 / (sum_terms + last_term)
    
    # Lq (Avg customers in queue)
    Lq = P0 * ((lam / mu)**s * rho) / (factorial(s) * (1 - rho)**2)
    
    # Wq (Avg waiting time)
    Wq = Lq / lam
    
    # Utilization (Average over all servers)
    Util = (lam / (s * mu)) * 100

    return Lq, Wq, Util

# -------------------------------
# Event Classes (Required for M/M/N)
# -------------------------------
class EventType(Enum):
    ARRIVAL = 1
    START = 2
    DEPART = 3

class Event:
    def __init__(self, customer_id, window_index, event_type, begin_time, end_time):
        self.customer_id = customer_id
        self.window = window_index
        self.type = event_type
        self.begin_time = begin_time
        self.end_time = end_time
    def __lt__(self, other):
        if self.end_time == other.end_time:
            return self.customer_id < other.customer_id
        return self.end_time < other.end_time

# -------------------------------
# GUI CALLBACK
# -------------------------------
def run_button(sender, app_data, user):
    dpg.set_value(TAG_LOG, "") # Clear log
    
    try:
        lam = dpg.get_value(TAG_LAMBDA)
        mu = dpg.get_value(TAG_MU)
        N = dpg.get_value(TAG_CUSTOMERS)
        reps = dpg.get_value(TAG_REPS)
        warm = dpg.get_value(TAG_WARMUP)
        servers = dpg.get_value(TAG_SERVERS)
        max_q = dpg.get_value(TAG_MAX_QUEUE)

        if lam <= 0 or mu <= 0 or N <= 0 or reps < 1 or servers < 1 or warm < 0 or warm >= N:
            log("❌ Input error: Check that all rates/counts are positive and warm-up is valid.")
            return
            
    except Exception:
        log("❌ Input error: Check that all values are valid numbers.")
        return

    # --- 1. M/M/1 Simulation ---
    log("▶ Running M/M/1 Simulation (Reps/Warm-up)...")
    sim_lq1, sim_wq1, sim_util1, q_curve1 = run_mm1_sim(lam, mu, N, warm, reps)
    
    # --- 1. M/M/N Simulation (Single Run) ---
    log("▶ Running M/M/N Simulation (Single Run)...")
    sim_lqn, sim_wqn, sim_utiln, q_curve_n = run_mmn_sim(lam, mu, N, servers, max_q)
    
    # --- 2. Theory ---
    thr_lq1, thr_wq1, thr_util1 = mmn_theory(lam, mu, 1) # M/M/1 is M/M/N where N=1
    thr_lqN, thr_wqN, thr_utilN = mmn_theory(lam, mu, servers)
    
    # Helper function for formatting theoretical infinity values
    def format_inf(val):
        return "Inf (Unstable)" if np.isinf(val) else f"{val:.4f}"
    def format_inf_util(val):
        return "N/A" if np.isinf(val) else f"{val:.2f} %"

    # --- 3. Update M/M/1 Results ---
    dpg.set_value(TAG_MM1_SIM_LQ, f"{sim_lq1:.4f}")
    dpg.set_value(TAG_MM1_SIM_WQ, f"{sim_wq1:.4f}")
    dpg.set_value(TAG_MM1_SIM_UTIL, f"{sim_util1*100:.2f} %")
    dpg.set_value(TAG_MM1_THR_LQ, format_inf(thr_lq1))
    dpg.set_value(TAG_MM1_THR_WQ, format_inf(thr_wq1))
    dpg.set_value(TAG_MM1_THR_UTIL, format_inf_util(thr_util1))
    
    # --- 4. Update M/M/N Results ---
    dpg.set_value(TAG_MMN_SIM_LQ, f"{sim_lqn:.4f}")
    dpg.set_value(TAG_MMN_SIM_WQ, f"{sim_wqn:.4f}")
    dpg.set_value(TAG_MMN_SIM_UTIL, f"{sim_utiln*100:.2f} %")
    dpg.set_value(TAG_MMN_THR_LQ, format_inf(thr_lqN))
    dpg.set_value(TAG_MMN_THR_WQ, format_inf(thr_wqN))
    dpg.set_value(TAG_MMN_THR_UTIL, format_inf_util(thr_utilN))
    
    log("✔ Both simulations finished.")

    # --- 5. Plotting Comparison ---
    # Clear previous plot items
    if dpg.does_item_exist("plot_mm1"):
        dpg.delete_item("plot_mm1")
    if dpg.does_item_exist("plot_mmn"):
        dpg.delete_item("plot_mmn")

    # Plot 1: M/M/1 Queue Size
    with dpg.plot(label=f"M/M/1 Queue Size vs Customer Index (Warm-up={warm}, Last Repetition)", height=300, width=450, parent=TAG_PLOT_GROUP, tag="plot_mm1"):
        dpg.add_plot_axis(dpg.mvXAxis, label="Customer Index")
        y1 = dpg.add_plot_axis(dpg.mvYAxis, label="Queue Size (Lq)")
        dpg.add_line_series(q_curve1[0], q_curve1[1], label="M/M/1 Queue", parent=y1, tag="series_mm1")
        
    # Plot 2: M/M/N Queue Size
    with dpg.plot(label=f"M/M/N Queue Size vs Customer Index (Servers={servers}, Single Run)", height=300, width=450, parent=TAG_PLOT_GROUP, tag="plot_mmn"):
        dpg.add_plot_axis(dpg.mvXAxis, label="Customer Index")
        y2 = dpg.add_plot_axis(dpg.mvYAxis, label="Queue Size (Lq)")
        dpg.add_line_series(q_curve_n[0], q_curve_n[1], label="M/M/N Queue", parent=y2, tag="series_mmn")

# -------------------------------
# GUI LAYOUT
# -------------------------------
dpg.create_context()

with dpg.window(label="M/M/1 vs M/M/N Queue Comparison", width=1020, height=900, tag="main_window"):

    dpg.add_text("1. Simulation Parameters (Apply to both M/M/1 and M/M/N)")
    dpg.add_separator()
    
    with dpg.group(horizontal=True):
        dpg.add_input_float(label="Arrival rate λ (1/Avg Inter-Arrival)", tag=TAG_LAMBDA, default_value=1.5, width=220)
        dpg.add_input_float(label="Service rate μ (1/Avg Service Time)", tag=TAG_MU, default_value=3.0, width=220)
        dpg.add_input_int(label="Customer Count (N)", tag=TAG_CUSTOMERS, default_value=600, width=220)
    
    dpg.add_spacer(height=10) # Using add_spacer for compatibility

    with dpg.group(horizontal=True):
        dpg.add_input_int(label="M/M/1 Repetitions (R)", tag=TAG_REPS, default_value=5, width=220)
        dpg.add_input_int(label="M/M/1 Warm-up (W)", tag=TAG_WARMUP, default_value=60, width=220)
        dpg.add_input_int(label="M/M/N Servers (s)", tag=TAG_SERVERS, default_value=2, width=220)
        dpg.add_input_int(label="M/M/N Max Queue (K)", tag=TAG_MAX_QUEUE, default_value=100, width=220)

    dpg.add_button(label="RUN COMPARISON", callback=run_button, width=200)

    dpg.add_spacer(height=20)
    dpg.add_separator()
    
    # --- 2. Results Comparison Table ---
    dpg.add_text("2. Performance Metrics Comparison")
    
    # Define the table structure
    table_id = dpg.add_table(header_row=True, resizable=True, policy=dpg.mvTable_SizingStretchProp, 
                             borders_outerH=True, borders_innerV=True, borders_innerH=True, borders_outerV=True, 
                             row_background=True, freeze_rows=1, tag=TAG_TABLE)
    
    # Table Columns
    dpg.add_table_column(label="Metric", parent=table_id)
    dpg.add_table_column(label="M/M/1 Sim Result", parent=table_id)
    dpg.add_table_column(label="M/M/1 Theory", parent=table_id)
    dpg.add_table_column(label="M/M/N Sim Result", parent=table_id)
    dpg.add_table_column(label="M/M/N Theory", parent=table_id)

    # Helper function to add a row of data
    def add_data_row(metric_label, sim1_tag, thr1_tag, simN_tag, thrN_tag):
        row_id = dpg.add_table_row(parent=table_id)
        dpg.add_text(metric_label, parent=row_id)
        dpg.add_input_text(readonly=True, tag=sim1_tag, parent=row_id)
        dpg.add_input_text(readonly=True, tag=thr1_tag, parent=row_id)
        dpg.add_input_text(readonly=True, tag=simN_tag, parent=row_id)
        dpg.add_input_text(readonly=True, tag=thrN_tag, parent=row_id)
        
    # Add Rows
    add_data_row("Lq (Avg Waiting Customers)", TAG_MM1_SIM_LQ, TAG_MM1_THR_LQ, TAG_MMN_SIM_LQ, TAG_MMN_THR_LQ)
    add_data_row("Wq (Avg Waiting Time)", TAG_MM1_SIM_WQ, TAG_MM1_THR_WQ, TAG_MMN_SIM_WQ, TAG_MMN_THR_WQ)
    add_data_row("Utilization (ρ)", TAG_MM1_SIM_UTIL, TAG_MM1_THR_UTIL, TAG_MMN_SIM_UTIL, TAG_MMN_THR_UTIL)


    dpg.add_separator()

    # --- 3. Plot Comparison ---
    dpg.add_text("3. Queue Size by Customer Index Comparison")
    with dpg.group(horizontal=True, tag=TAG_PLOT_GROUP):
        # Plots will be dynamically added here by run_button
        pass 

    dpg.add_separator()
    dpg.add_text("Log")
    dpg.add_input_text(multiline=True, width=1000, height=100, tag=TAG_LOG, readonly=True)

dpg.create_viewport(title='M/M/1 vs M/M/N Comparison Tool', width=1040, height=940)
dpg.setup_dearpygui()
dpg.show_viewport()
dpg.start_dearpygui()
dpg.destroy_context()