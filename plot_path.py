from matplotlib import animation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation
import glob
import re
ONE_UAV = False
UAV_FOCUS = 2

def get_num_uavs():
    """Get number of UAVs from UAV*.txt files or input fallback."""
    uav_files = glob.glob("UAV*.txt")
    if uav_files:
        ids = [int(re.match(r'UAV(\d+)\.txt', f).group(1)) for f in uav_files]
        return max(ids) + 1
    n = int(input("How many UAVs are there? (Check SimParams.ini) "))
    return n

def import_uav(file_path):
    df = pd.read_csv(file_path, sep=' ', header=None)
    df.columns = ['t', 'x', 'y', 'az']
    return df

def import_cmds(file_path):
    df = pd.read_csv(file_path, sep=r'\s+', header=None)
    df.columns = ['t', 'uav_id', 'x', 'y', 'dir', 'through']
    if ONE_UAV:
        df = df[df['uav_id'] == UAV_FOCUS]
        df = df.drop(columns=['uav_id'])
    return df

def animate_multi_uav(uav_datas, cmds_data, num_uavs, uav_ids_loaded):
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlabel('X-axis')
    ax.set_ylabel('Y-axis')
    ax.grid()
    ax.set_aspect('equal', adjustable='datalim')

    # Pre-generate colors for all possible UAVs
    colors = plt.cm.tab10(np.linspace(0, 1, num_uavs))

    # Only create artists for loaded UAVs
    path_lines = []
    current_markers = []
    target_scatter = ax.scatter([], [], marker='x', color='red', s=50, label='Targets')

    for uav_id in uav_ids_loaded:
        i = uav_id - 1  # 0-based color index
        color = colors[i]
        line, = ax.plot([], [], color=color, linewidth=2, label=f'UAV{uav_id} path')
        path_lines.append(line)
        marker, = ax.plot([], [], marker='o', color=color, markersize=8, 
                          markeredgecolor='white', markeredgewidth=1, label=f'UAV{uav_id} pos')
        current_markers.append(marker)

    def init():
        all_x = pd.concat([df['x'] for df in uav_datas] + [cmds_data['x']])
        all_y = pd.concat([df['y'] for df in uav_datas] + [cmds_data['y']])
        ax.set_xlim(all_x.min() - 20, all_x.max() + 20)
        ax.set_ylim(all_y.min() - 20, all_y.max() + 20)
        for line in path_lines:
            line.set_data([], [])
        for marker in current_markers:
            marker.set_data([], [])
        target_scatter.set_offsets(np.empty((0, 2)))
        return path_lines + current_markers + [target_scatter]

    def update(frame_t):
        # Match loaded data to artists (1:1 since we create only for loaded)
        for line, marker, uav_data in zip(path_lines, current_markers, uav_datas):
            path_data = uav_data[uav_data['t'] <= frame_t]
            line.set_data(path_data['x'], path_data['y'])
            if not path_data.empty:
                last = path_data.iloc[-1]
                marker.set_data([last['x']], [last['y']])
            else:
                marker.set_data([], [])

        current_targets = cmds_data[cmds_data['t'] <= frame_t]
        pts = np.column_stack([current_targets['x'], current_targets['y']]) if not current_targets.empty else np.empty((0, 2))
        target_scatter.set_offsets(pts)
        
        return path_lines + current_markers + [target_scatter]

    max_t = max([df['t'].max() for df in uav_datas] + [cmds_data['t'].max()])
    ani = FuncAnimation(fig, update, frames=np.arange(0, max_t + 0.1, 0.1),
                        init_func=init, blit=True, interval=50, repeat=False)

    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.title('Multi-UAV paths with time-relevant targets')
    plt.tight_layout()
    
    # Save as GIF - uncomment to use instead of plt.show()
    # writer = animation.PillowWriter(fps=15)
    # ani.save('uav_simulation.gif', writer=writer)
    # print("GIF saved as uav_simulation.gif")
    
    plt.show()
    return ani

if __name__ == "__main__":
    num_uavs = get_num_uavs()
    uav_datas = []
    uav_ids_loaded = []  # Track which UAVs were actually loaded

    load_range = [UAV_FOCUS] if ONE_UAV else range(num_uavs)
    for i in load_range:
        uav_file = f"UAV{i}.txt"
        try:
            uav = import_uav(uav_file)
            uav_datas.append(uav)
            uav_ids_loaded.append(i)
            print(f"Loaded {len(uav)} points for UAV{i}")
        except FileNotFoundError:
            print(f"Warning: {uav_file} not found, skipping UAV{i}")
    
    cmds = import_cmds("SimCmds.txt")
    print(f"Loaded {len(cmds)} target commands")
    
    if uav_datas:
        ani = animate_multi_uav(uav_datas, cmds, num_uavs, uav_ids_loaded)
    else:
        print("No UAV data found!")
