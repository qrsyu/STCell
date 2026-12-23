from matplotlib import pyplot as plt
from matplotlib.colors import to_rgba, to_rgb
trial_colours = {
    2:  '#297270',   # Trial 1
    10: '#299D8F',   # Trial 2
    50: '#8AB07C',   # Trial 3
    90: '#E7C66B',   # Trial 4
    98: '#F3A361',   # Trial 5
}
def transit_colour(n):
    if n in trial_colours:
        return to_rgba(trial_colours[n], 1)
    lo = max(k for k in trial_colours if k < n)
    hi = min(k for k in trial_colours if k > n)
    w = (n - lo) / (hi - lo)
    rgb = [(1 - w) * a + w * b
           for a, b in zip(to_rgb(trial_colours[lo]), to_rgb(trial_colours[hi]))]
    return to_rgba(rgb, 0.5)

# colours = ['#297270', '#299D8F', '#8AB07C',  '#E7C66B', '#F3A361']
# colours = [ "#A3432B",  '#E66D50', '#F3A361','#E7C66B','#8AB07C',
#            "#4E975E", '#299D8F', '#297270', '#274753']

# The following numbers are computed by running:
# code/plot_place_cells.py --load_data 2TS2WSMS_varyX --data_type npy
num_place_cells = [100, 129, 109, 85, 68, 60, 53, 53, 20, 2, 1]
num_place_cells.reverse()
num_spatial_channels = [2, 4, 10, 20, 40, 50, 60, 80, 90, 96, 98]
num_temporal_channels = [100 - n for n in num_spatial_channels]

num_place_cells = {
    2: 100, 
    4: 129, 
    10: 109, 
    20: 85, 
    40: 68, 
    50: 60,
    60: 53, 
    80: 53, 
    90: 20, 
    96: 2, 
    98: 1,
}
channels = sorted(num_place_cells)
counts = [num_place_cells[n] for n in channels]
colours = [transit_colour(n) for n in channels]
edges = ['black' if n in trial_colours else 'none' for n in channels]

# Generate a histogram
fig, ax = plt.subplots(figsize=(4, 3), dpi=500)
ax.bar(channels, counts, color=colours, width=3, edgecolor=edges)
# Plot a dashed line 
ax.plot([channels[0], channels[-1]], [counts[0], counts[-1]], 
        linestyle='--', color='black', alpha=0.5)
ax.set_xlabel('Number of temporal channels')
ax.set_ylabel('Number of place cells')
plt.tight_layout()
plt.savefig('code/fig/fig5_hist.png', transparent=True, dpi=500)