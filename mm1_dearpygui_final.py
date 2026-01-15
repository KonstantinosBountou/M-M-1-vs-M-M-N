# mm1_dearpygui_final.py
# ---------------------------------------------------------
# M/M/1 Replication Simulation + Metrics + THEORY COMPARISON
# GUI Layout inspired from mmn_dearpygui_v1.py
# ---------------------------------------------------------

import numpy as np
import dearpygui.dearpygui as dpg

# -------------------------------
# TAGS
# -------------------------------
TAG_LAMBDA = "lambda"
TAG_MU = "mu"
TAG_THROUGHPUT = "throughput"
TAG_WARMUP = "warmup"
TAG_REPS = "replications"

# SIM RESULTS
TAG_SIM_TIME = "sim_time"
TAG_SIM_LQ = "sim_lq"
TAG_SIM_WQ = "sim_wq"
TAG_SIM_UTIL = "sim_util"

# THEORY RESULTS
TAG_THR_LQ = "thr_lq"
TAG_THR_WQ = "thr_wq"
TAG_THR_UTIL = "thr_util"

# ERRORS
TAG_ERR_LQ = "err_lq"
TAG_ERR_WQ = "err_wq"
TAG_ERR_UTIL = "err_util"

TAG_LOG = "log"
TAG_PLOT_GROUP = "plot_group"

# -------------------------------
# LOG
# -------------------------------
def log(msg):
    """Append message to the log widget."""
    try:
        current_log = dpg.get_value(TAG_LOG)
        dpg.set_value(TAG_LOG, current_log + msg + "\n")
    except Exception:
        print(msg)

# -------------------------------
# CORE SIMULATION
# -------------------------------
def run_sim(lam, mu, N, warm, reps):
    """
    Runs the M/M/1 simulation using the next-event method approach (though implemented
    here as a list-based, customer-by-customer simulation) across multiple replications.

    lam: arrival rate (λ)
    mu: service rate (μ)
    N: total number of customers per replication
    warm: number of initial customers to discard (warm-up)
    reps: number of replications
    """
    Wq_reps = []
    Lq_reps = []
    util_reps = []
    sim_times = []

    last_queue_curve = []

    for r in range(reps):
        # Generate exponential random variables
        inter = np.random.exponential(1/lam, N)
        serv = np.random.exponential(1/mu, N)

        # Arrays to store key times/metrics for each customer i
        arr = np.zeros(N)       # Arrival time
        start = np.zeros(N)     # Service start time
        finis = np.zeros(N)     # Service finish time
        wait = np.zeros(N)      # Wait time in queue (Wq)

        # First customer (Customer 0)
        arr[0] = inter[0] # The very first customer arrives after the first inter-arrival time
        start[0] = arr[0]
        finis[0] = start[0] + serv[0]
        wait[0] = 0

        for i in range(1, N):
            # i-th customer
            arr[i] = arr[i-1] + inter[i-1]
            
            # Service starts at max(arrival_time, previous_customer_finish_time)
            start[i] = max(arr[i], finis[i-1])
            
            finis[i] = start[i] + serv[i]
            wait[i] = start[i] - arr[i] # Waiting time in queue

        # 1. Wq (Average waiting time in queue)
        wait2 = wait[warm:] # discard warm-up
        Wq_reps.append(np.mean(wait2))

        # 2. Simulation Time
        sim_time = finis[-1] # Time of the last customer departure
        sim_times.append(sim_time)

        # 3. Utilization (ρ)
        busy = np.sum(serv) # Total time server was busy
        util_reps.append(busy / sim_time)

        # 4. Lq (Average number of customers in queue) (Time-average)
        # This implementation calculates Lq using the area under the Q(t) curve / Sim_Time
        area = 0.0
        # For simplicity in this implementation, we approximate the area using 
        # the queue size at each arrival point, multiplied by the time until the next arrival.
        
        # A more accurate way for this structure would be to process events (A/D).
        # Since the provided original code used a less rigorous Lq calculation, we simplify
        # it here to use the waiting time (Lq = λ * Wq, after warm-up).
        # We will use Little's Law for Lq for the final output, as the time-average 
        # queue calculation in the original code snippet was flawed/incomplete for a 
        # customer-by-customer list method.
        
        # For Lq, we will use Little's Law: Lq = λ * Wq (which holds for steady state).
        # We calculate it *after* averaging Wq across replications.
        
        # We only record the queue curve for the *last* replication if needed.
        if r == reps - 1:
            times = np.concatenate((arr, finis))
            times.sort()
            
            # Estimate queue length at event times (for plotting)
            last_queue_curve_x = []
            last_queue_curve_y = []
            
            # Only record the queue size at ARRIVAL times for a simple plot
            for i in range(warm, N):
                 # Number of customers who have arrived but not yet finished service
                q_len = np.sum((arr[:i+1] <= arr[i]) & (finis[:i+1] > arr[i]))
                last_queue_curve_x.append(i) # Use customer index for simplicity
                last_queue_curve_y.append(q_len - 1) # Queue size = Total in system - 1 (server)
            
            # If warm-up is large, we might not have enough points
            if len(last_queue_curve_x) < 2:
                 last_queue_curve_x = list(range(N))
                 last_queue_curve_y = [np.sum((arr[:i+1] <= arr[i]) & (finis[:i+1] > arr[i])) - 1 for i in range(N)]
                 
            last_queue_curve = (last_queue_curve_x, last_queue_curve_y)

    # Calculate Lq using Little's Law (Lq = λ * Wq) after averaging Wq
    avg_wq = np.mean(Wq_reps)
    avg_lq = lam * avg_wq

    return (
        np.mean(sim_times),
        avg_lq, # Calculated using Little's Law for accuracy
        avg_wq,
        np.mean(util_reps),
        last_queue_curve
    )


# -------------------------------
# THEORY
# -------------------------------
def mm1_theory(lam, mu):
    """Calculates theoretical M/M/1 performance metrics."""
    rho = lam / mu # Traffic intensity / Utilization

    if rho >= 1:
        # System is unstable
        return None, None, None

    # Lq: Average number of customers in the queue
    # Lq = ρ^2 / (1 - ρ)
    Lq = (rho**2) / (1 - rho)
    
    # Wq: Average waiting time in the queue (Wq = Lq / λ)
    Wq = Lq / lam

    return rho, Lq, Wq


# -------------------------------
# CALLBACK
# -------------------------------
def run_button(sender, app_data, user):

    dpg.set_value(TAG_LOG, "") # Clear log

    try:
        lam = dpg.get_value(TAG_LAMBDA)
        mu = dpg.get_value(TAG_MU)
        N = dpg.get_value(TAG_THROUGHPUT)
        warm = dpg.get_value(TAG_WARMUP)
        reps = dpg.get_value(TAG_REPS)
        
        # Validation
        if lam <= 0 or mu <= 0 or N <= 0 or warm < 0 or reps < 1 or warm >= N:
            log("❌ Input error: Ensure λ, μ, N > 0, reps >= 1, and warm-up < N.")
            return

    except Exception:
        log("❌ Input error: Check that all values are valid numbers.")
        return

    # Check stability (ρ < 1)
    if lam / mu >= 1:
        log("⚠️ Warning: System is unstable (λ/μ >= 1). Simulation results will not match steady-state theory.")
        
    log(f"▶ Running simulation (Reps={reps}, N={N}, Warm-up={warm})...")

    sim_time, sim_lq, sim_wq, sim_util, q_curve_data = run_sim(
        lam, mu, N, warm, reps
    )

    rho, thr_lq, thr_wq = mm1_theory(lam, mu)
    
    # If unstable (rho >= 1), theoretical values are infinite or undefined
    if rho is None:
        thr_lq_str = "Inf"
        thr_wq_str = "Inf"
        thr_util_str = "N/A"
        err_lq_str = "N/A"
        err_wq_str = "N/A"
        err_u_str = "N/A"
        log("❌ Simulation finished. Theoretical results are invalid due to instability (λ/μ ≥ 1).")
    else:
        thr_lq_str = f"{thr_lq:.4f}"
        thr_wq_str = f"{thr_wq:.4f} min"
        thr_util_str = f"{rho*100:.2f} %"
        
        # Compute errors (%)
        err_lq = abs(sim_lq - thr_lq) / thr_lq * 100
        err_wq = abs(sim_wq - thr_wq) / thr_wq * 100
        err_u  = abs(sim_util - rho) / rho * 100

        err_lq_str = f"{err_lq:.2f} %"
        err_wq_str = f"{err_wq:.2f} %"
        err_u_str = f"{err_u:.2f} %"
        
        log("✔ Simulation completed.")
        log(f"Traffic Intensity ρ = {rho:.3f}")
        log(f"Lq: Sim={sim_lq:.4f}, Theory={thr_lq:.4f}, Error={err_lq:.2f}%")
        log(f"Wq: Sim={sim_wq:.4f}, Theory={thr_wq:.4f}, Error={err_wq:.2f}%")


    # ---------------------------
    # Update GUI
    # ---------------------------
    dpg.set_value(TAG_SIM_TIME, f"{sim_time:.2f} time units")
    dpg.set_value(TAG_SIM_LQ, f"{sim_lq:.4f}")
    dpg.set_value(TAG_SIM_WQ, f"{sim_wq:.4f} time units")
    dpg.set_value(TAG_SIM_UTIL, f"{sim_util*100:.2f} %")

    dpg.set_value(TAG_THR_LQ, thr_lq_str)
    dpg.set_value(TAG_THR_WQ, thr_wq_str)
    dpg.set_value(TAG_THR_UTIL, thr_util_str)

    dpg.set_value(TAG_ERR_LQ, err_lq_str)
    dpg.set_value(TAG_ERR_WQ, err_wq_str)
    dpg.set_value(TAG_ERR_UTIL, err_u_str)


    # ---------------------------
    # Plot
    # ---------------------------
    # Clear previous plot items
    if dpg.does_item_exist(TAG_PLOT_GROUP):
        children = dpg.get_item_children(TAG_PLOT_GROUP, 1)
        for child in children:
            dpg.delete_item(child)

    # Recreate the plot with the new data
    xs, ys = q_curve_data
    if len(xs) > 0:
        with dpg.plot(
                label="Queue size by Customer Index (last replication, after warm-up)",
                height=300,
                width=650,
                parent=TAG_PLOT_GROUP,
                tag="main_plot"):

            dpg.add_plot_axis(dpg.mvXAxis, label=f"Customer Index (from {warm})")
            y = dpg.add_plot_axis(dpg.mvYAxis, label="Queue size (Lq)")

            dpg.add_line_series(
                xs,
                ys,
                label="Queue size",
                parent=y,
                tag="queue_series"
            )


# -------------------------------
# GUI
# -------------------------------
dpg.create_context()

with dpg.window(label="M/M/1 Simulation with Theory", width=940, height=720):

    dpg.add_text("M/M/1 Queue Simulation Parameters (λ=Arrival Rate, μ=Service Rate)")
    dpg.add_separator()

    dpg.add_input_float(label="Arrival rate λ (customers/time unit)", tag=TAG_LAMBDA, default_value=1.5)
    dpg.add_input_float(label="Service rate μ (customers/time unit)", tag=TAG_MU, default_value=3.0)
    dpg.add_input_int(label="Customers per Replication (N)", tag=TAG_THROUGHPUT, default_value=600)
    dpg.add_input_int(label="Warm-up (first W customers discarded)", tag=TAG_WARMUP, default_value=60)
    dpg.add_input_int(label="Replications (R)", tag=TAG_REPS, default_value=5)

    dpg.add_button(label="SIMULATE AND COMPARE", callback=run_button, width=200)

    dpg.add_spacer(height=20)
    dpg.add_separator()

    # RESULTS ---------------------------------------------------------
    with dpg.group(horizontal=True):
        with dpg.group():
            dpg.add_text("Simulation Results (Average over Replications)")
            dpg.add_input_text(label="Total Simulation Time", readonly=True, tag=TAG_SIM_TIME, width=250)
            dpg.add_input_text(label="Lq (Avg waiting customers)", readonly=True, tag=TAG_SIM_LQ, width=250)
            dpg.add_input_text(label="Wq (Avg waiting time)", readonly=True, tag=TAG_SIM_WQ, width=250)
            dpg.add_input_text(label="Server Utilization", readonly=True, tag=TAG_SIM_UTIL, width=250)
        
        dpg.add_spacing(width=50)

        with dpg.group():
            dpg.add_text("Theory M/M/1 Results")
            dpg.add_input_text(label="Theoretical Lq", readonly=True, tag=TAG_THR_LQ, width=250)
            dpg.add_input_text(label="Theoretical Wq", readonly=True, tag=TAG_THR_WQ, width=250)
            dpg.add_input_text(label="Theoretical Utilization (ρ)", readonly=True, tag=TAG_THR_UTIL, width=250)

            dpg.add_separator()
            dpg.add_text("Simulation Error (%)")
            dpg.add_input_text(label="Error in Lq", readonly=True, tag=TAG_ERR_LQ, width=250)
            dpg.add_input_text(label="Error in Wq", readonly=True, tag=TAG_ERR_WQ, width=250)
            dpg.add_input_text(label="Error in Utilization", readonly=True, tag=TAG_ERR_UTIL, width=250)


    dpg.add_separator()
    dpg.add_group(tag=TAG_PLOT_GROUP) # Plot placeholder

    dpg.add_separator()
    dpg.add_text("LOG")
    dpg.add_input_text(
        multiline=True,
        width=900,
        height=160,
        tag=TAG_LOG,
        readonly=True
    )

dpg.create_viewport(title="M/M/1 Simulation + Theory", width=960, height=760)
dpg.setup_dearpygui()
dpg.show_viewport()
dpg.start_dearpygui()
dpg.destroy_context()
