# mmn_dearpygui_v3_customer_index.py
import queue
import numpy as np
import dearpygui.dearpygui as dpg
from enum import Enum
from math import factorial

# -------------------------------
# Global parameters
# -------------------------------
avg_arrival_time = 0.2
avg_service_time = 1.0
customer_count = 100
max_queue_length = 20
window_count = 3
log_enabled = True
stop_when_full = True

# Runtime counters
served_customer_count = 0
total_wait_time = 0.0
simulation_time = 0.0
last_event_time = 0.0
wait_queue_time_accumulator = 0.0
customer_arrival_times = {}  # Store arrival times to calculate Lq by index
customer_finish_times = {}   # Store finish times to calculate Lq by index

# Per-window bookkeeping
window_is_idle = []
window_service_time = []
window_last_start_time = []

# Plot & event containers
event_pq = queue.PriorityQueue()
waiting_queue = queue.Queue()

# -------------------------------
# GUI tags
# -------------------------------
TAG_AVG_ARRIVAL = "avg_arrival"
TAG_AVG_SERVICE = "avg_service"
TAG_CUSTOMER_COUNT = "customer_count"
TAG_MAX_QUEUE = "max_queue"
TAG_WINDOW_COUNT = "window_count"
TAG_SHOW_LOG = "show_log"
TAG_STOP_WHEN_FULL = "stop_when_full"
TAG_LOG_WIDGET = "log_widget"
TAG_CURRENT_TIME = "current_time"
TAG_AVG_WAIT_CUSTOMERS = "avg_wait_customers"
TAG_AVG_WAIT_TIME = "avg_wait_time"
TAG_SERVER_UTIL = "server_util"

# THEORY TAGS
TAG_THEORY_LQ = "theory_lq"
TAG_THEORY_WQ = "theory_wq"
TAG_THEORY_UTIL = "theory_util"

# PLOT TAGS
TAG_PLOT = "queue_plot"
TAG_Y_AXIS = "y_axis"

# -------------------------------
# Event classes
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
    def log_info(self):
        if not log_enabled:
            return
        if self.type == EventType.ARRIVAL:
            append_log(f"Customer {self.customer_id} arrived at {round(self.begin_time,2)} min")
        elif self.type == EventType.START:
            append_log(f"Customer {self.customer_id} started service at window {self.window+1} at {round(self.end_time,2)} min")
        elif self.type == EventType.DEPART:
            append_log(f"Customer {self.customer_id} departed at {round(self.end_time,2)} min")

# -------------------------------
# Logging
# -------------------------------
def append_log(text: str):
    try:
        cur = dpg.get_value(TAG_LOG_WIDGET)
        dpg.set_value(TAG_LOG_WIDGET, cur + text + "\n")
    except Exception:
        print(text)

# -------------------------------
# M/M/N Theory
# -------------------------------
def mmn_theory(lambda_rate, mu_rate, servers):
    rho = lambda_rate / (servers * mu_rate)
    
    if lambda_rate >= servers * mu_rate:
        return float('inf'), float('inf'), float('inf')

    # Compute P0
    sum_terms = sum([(lambda_rate / mu_rate)**k / factorial(k) for k in range(servers)])
    last_term = ((lambda_rate / mu_rate)**servers / factorial(servers)) * (servers * mu_rate) / (servers * mu_rate - lambda_rate) 
    P0 = 1 / (sum_terms + last_term)
    
    # Lq formula
    Lq = P0 * ((lambda_rate / mu_rate)**servers * rho) / (factorial(servers) * (1 - rho)**2)
    
    Wq = Lq / lambda_rate
    Util = rho * 100
    
    return Lq, Wq, Util

# -------------------------------
# Simulation functions
# -------------------------------
def reset_globals():
    global served_customer_count, total_wait_time, simulation_time, last_event_time, wait_queue_time_accumulator
    global window_is_idle, window_service_time, window_last_start_time, event_pq, waiting_queue
    global customer_arrival_times, customer_finish_times
    
    served_customer_count = 0
    total_wait_time = 0.0
    simulation_time = 0.0
    last_event_time = 0.0
    wait_queue_time_accumulator = 0.0
    customer_arrival_times = {}
    customer_finish_times = {}
    
    window_is_idle = []
    window_service_time = []
    window_last_start_time = []
    event_pq = queue.PriorityQueue()
    waiting_queue = queue.Queue()
    
    try:
        dpg.set_value(TAG_LOG_WIDGET, "")
        dpg.set_value(TAG_CURRENT_TIME, "00.00 min")
        dpg.set_value(TAG_AVG_WAIT_CUSTOMERS, "0")
        dpg.set_value(TAG_AVG_WAIT_TIME, "00.00 min")
        dpg.set_value(TAG_SERVER_UTIL, "00.00 %")
        dpg.set_value(TAG_THEORY_LQ, "0")
        dpg.set_value(TAG_THEORY_WQ, "00.00 min")
        dpg.set_value(TAG_THEORY_UTIL, "00.00 %")
    except Exception:
        pass

def initialize_simulation():
    reset_globals()
    for _ in range(window_count):
        window_is_idle.append(True)
        window_service_time.append(0.0)
        window_last_start_time.append(0.0)
        
    current_time = 0.0
    next_customer_id = 1
    for _ in range(customer_count):
        inter_arrival = np.random.exponential(avg_arrival_time) if avg_arrival_time > 0 else 0.0
        current_time += inter_arrival
        event_pq.put(Event(next_customer_id, -1, EventType.ARRIVAL, current_time, current_time))
        next_customer_id += 1

def find_idle_window():
    for i in range(window_count):
        if window_is_idle[i]:
            return i
    return -1

def update_metrics_and_record():
    global simulation_time, wait_queue_time_accumulator, total_wait_time, served_customer_count
    
    if simulation_time > 0:
        avg_wait_customers = wait_queue_time_accumulator / simulation_time
    else:
        avg_wait_customers = 0.0
        
    if served_customer_count > 0:
        avg_wait_time = total_wait_time / served_customer_count
    else:
        avg_wait_time = 0.0
        
    if window_count > 0 and simulation_time > 0:
        utilizations = [window_service_time[i] / simulation_time for i in range(window_count)]
        server_util = sum(utilizations) / window_count * 100
    else:
        server_util = 0.0
    
    # Update GUI fields synchronously
    dpg.set_value(TAG_CURRENT_TIME, f"{round(simulation_time,2)} min")
    dpg.set_value(TAG_AVG_WAIT_CUSTOMERS, f"{round(avg_wait_customers,2)}")
    dpg.set_value(TAG_AVG_WAIT_TIME, f"{round(avg_wait_time,2)} min")
    dpg.set_value(TAG_SERVER_UTIL, f"{round(server_util,2)} %")

def run_simulation_core():
    global simulation_time, last_event_time, wait_queue_time_accumulator, total_wait_time, served_customer_count
    global customer_arrival_times, customer_finish_times
    
    initialize_simulation()
    append_log("Simulation initialized.")
    
    while not event_pq.empty():
        current_event = event_pq.get()
        last_event_time = simulation_time
        simulation_time = current_event.end_time
        
        # Integrate queue length over time
        wait_queue_time_accumulator += waiting_queue.qsize() * (simulation_time - last_event_time)
        
        cid = current_event.customer_id
        arrival_time_of_cid = current_event.begin_time
        current_event.log_info()
        
        if current_event.type == EventType.ARRIVAL:
            customer_arrival_times[cid] = arrival_time_of_cid # Record arrival time
            idle = find_idle_window()
            if idle != -1:
                event_pq.put(Event(cid, idle, EventType.START, arrival_time_of_cid, simulation_time))
            else:
                if waiting_queue.qsize() == max_queue_length:
                    if stop_when_full:
                        append_log("Maximum queue length reached. Simulation stopped.")
                        break
                    else:
                        append_log(f"Customer {cid} left (queue full).")
                else:
                    waiting_queue.put(current_event)
                    
        elif current_event.type == EventType.START:
            w = current_event.window
            window_is_idle[w] = False
            window_last_start_time[w] = simulation_time
            service_time = np.random.exponential(avg_service_time) if avg_service_time > 0 else 0.0
            event_pq.put(Event(cid, w, EventType.DEPART, arrival_time_of_cid, simulation_time + service_time))
            
        elif current_event.type == EventType.DEPART:
            w = current_event.window
            customer_finish_times[cid] = simulation_time # Record finish time
            
            total_wait_time += (simulation_time - customer_arrival_times.get(cid, arrival_time_of_cid))
            served_customer_count += 1
            window_service_time[w] += (simulation_time - window_last_start_time[w])
            
            if waiting_queue.empty():
                window_is_idle[w] = True
            else:
                nxt = waiting_queue.get()
                event_pq.put(Event(nxt.customer_id, w, EventType.START, nxt.begin_time, simulation_time))
                
        update_metrics_and_record()
        
    append_log("Simulation finished.")

def get_queue_curve_by_customer():
    """
    Calculates the queue size (number of waiting customers) 
    at the arrival instant of each customer.
    """
    if not customer_arrival_times or not customer_finish_times:
        return [], []

    # Convert dictionaries to sorted lists based on customer ID
    arr_times = [customer_arrival_times[cid] for cid in sorted(customer_arrival_times.keys())]
    fin_times = [customer_finish_times.get(cid) for cid in sorted(customer_arrival_times.keys())]
    
    # We only have finish times for served customers. Filter out incomplete runs if needed.
    # In this single-run model, we use the total intended customer count.
    
    xs = [] # Customer index
    ys = [] # Queue size at arrival
    
    for i in range(customer_count):
        cid = i + 1
        
        # We need the arrival time of the current customer (t_arr)
        t_arr = customer_arrival_times.get(cid)
        if t_arr is None:
            # If the loop breaks early (e.g., queue full), we stop
            break 
        
        # Calculate queue size at t_arr:
        # Queue size = (Customers arrived <= t_arr) AND (Customers finished service > t_arr) - Servers
        
        q_size = 0
        total_in_system = 0
        
        # Iterate over all customers (1 to cid)
        for j in range(1, customer_count + 1):
            arr_j = customer_arrival_times.get(j)
            fin_j = customer_finish_times.get(j)
            
            if arr_j is None:
                continue
                
            # Check if customer j is in the system at t_arr
            is_arrived = (arr_j <= t_arr)
            is_not_finished = (fin_j is None) or (fin_j > t_arr)
            
            if is_arrived and is_not_finished:
                total_in_system += 1

        # Queue size = Total in system - min(Total in system, window_count)
        # This is the number waiting (not being served)
        q_size = max(0, total_in_system - window_count)
        
        xs.append(cid)
        ys.append(q_size)
        
    return xs, ys

# -------------------------------
# GUI callback
# -------------------------------
def on_click_simulate(sender, app_data, user_data):
    global avg_arrival_time, avg_service_time, customer_count, max_queue_length, window_count, log_enabled, stop_when_full
    
    # 1. Read inputs
    try:
        avg_arrival_time = float(dpg.get_value(TAG_AVG_ARRIVAL))
        avg_service_time = float(dpg.get_value(TAG_AVG_SERVICE))
        customer_count = int(dpg.get_value(TAG_CUSTOMER_COUNT))
        max_queue_length = int(dpg.get_value(TAG_MAX_QUEUE))
        window_count = int(dpg.get_value(TAG_WINDOW_COUNT))
        log_enabled = bool(dpg.get_value(TAG_SHOW_LOG))
        stop_when_full = bool(dpg.get_value(TAG_STOP_WHEN_FULL))
    except Exception as e:
        append_log(f"Error reading inputs: {e}")
        return

    # 2. Run simulation
    reset_globals()
    append_log("Starting simulation...")
    run_simulation_core()

    # 3. Get plot data (Queue size by Customer Index)
    xs, ys = get_queue_curve_by_customer()
    
    # 4. Update plot
    if len(xs) == 0:
        xs = [0]; ys = [0]
    
    # Clear and recreate plot items
    if dpg.does_item_exist("queue_series"):
        dpg.delete_item("queue_series")
        
    if dpg.does_item_exist(TAG_PLOT):
        dpg.delete_item(TAG_PLOT)

    with dpg.plot(label="Queue size by Customer Index", height=300, width=600, parent="plot_group", tag=TAG_PLOT):
        dpg.add_plot_legend()
        dpg.add_plot_axis(dpg.mvXAxis, label="Customer Index") # Changed X-axis label
        dpg.add_plot_axis(dpg.mvYAxis, label="Queue size (Lq)", tag=TAG_Y_AXIS)
        dpg.add_line_series(xs, ys, parent=TAG_Y_AXIS, tag="queue_series", label="Queue size")

    # 5. Compute M/M/N theory
    lambda_rate = 1 / avg_arrival_time
    mu_rate = 1 / avg_service_time
    try:
        lq, wq, util = mmn_theory(lambda_rate, mu_rate, window_count)
        
        # Handle unstable system (rho >= 1)
        if np.isinf(lq) or np.isinf(wq):
            dpg.set_value(TAG_THEORY_LQ, "Inf (Unstable)")
            dpg.set_value(TAG_THEORY_WQ, "Inf (Unstable)")
            dpg.set_value(TAG_THEORY_UTIL, f"{util:.2f} %")
            append_log(f"⚠️ Warning: System is unstable (ρ >= 1). Theoretical results are infinite.")
        else:
            dpg.set_value(TAG_THEORY_LQ, f"{lq:.4f}")
            dpg.set_value(TAG_THEORY_WQ, f"{wq:.4f} min")
            dpg.set_value(TAG_THEORY_UTIL, f"{util:.2f} %")
    except Exception:
        dpg.set_value(TAG_THEORY_LQ, "N/A")
        dpg.set_value(TAG_THEORY_WQ, "N/A")
        dpg.set_value(TAG_THEORY_UTIL, "N/A")
        append_log("❌ Error calculating M/M/N theory.")


# -------------------------------
# GUI layout
# -------------------------------
dpg.create_context()
with dpg.window(label="M/M/N Queue Simulation + Theory", width=950, height=800):
    dpg.add_text("Simulation Parameters")
    dpg.add_input_float(label="Average inter-arrival time [min]", default_value=0.2, tag=TAG_AVG_ARRIVAL)
    dpg.add_input_float(label="Average service time [min]", default_value=1.0, tag=TAG_AVG_SERVICE)
    dpg.add_input_int(label="Customer count", default_value=100, tag=TAG_CUSTOMER_COUNT)
    dpg.add_input_int(label="Max queue length", default_value=20, tag=TAG_MAX_QUEUE)
    dpg.add_input_int(label="Window count (servers)", default_value=3, tag=TAG_WINDOW_COUNT)
    dpg.add_checkbox(label="Show log", default_value=True, tag=TAG_SHOW_LOG)
    dpg.add_checkbox(label="Stop when queue full", default_value=True, tag=TAG_STOP_WHEN_FULL)
    dpg.add_button(label="Simulate", callback=on_click_simulate)
    dpg.add_separator()
    dpg.add_text("Results / Live")
    dpg.add_input_text(label="Current Simulation Time", default_value="00.00 min", tag=TAG_CURRENT_TIME, readonly=True)
    dpg.add_input_text(label="Average Waiting Customers (time-average)", default_value="0", tag=TAG_AVG_WAIT_CUSTOMERS, readonly=True)
    dpg.add_input_text(label="Average Waiting Time", default_value="00.00 min", tag=TAG_AVG_WAIT_TIME, readonly=True)
    dpg.add_input_text(label="Server Utilization", default_value="00.00 %", tag=TAG_SERVER_UTIL, readonly=True)
    dpg.add_separator()
    dpg.add_text("M/M/N Theory")
    dpg.add_input_text(label="Lq (queue length)", readonly=True, tag=TAG_THEORY_LQ)
    dpg.add_input_text(label="Wq (wait time)", readonly=True, tag=TAG_THEORY_WQ)
    dpg.add_input_text(label="Server Utilization", readonly=True, tag=TAG_THEORY_UTIL)
    dpg.add_group(tag="plot_group")
    dpg.add_separator()
    dpg.add_text("Log")
    dpg.add_input_text(multiline=True, width=900, height=200, tag=TAG_LOG_WIDGET)

dpg.create_viewport(title='M/M/N Queue Simulation + Theory', width=960, height=780)
dpg.setup_dearpygui()
dpg.show_viewport()
dpg.start_dearpygui()
dpg.destroy_context()