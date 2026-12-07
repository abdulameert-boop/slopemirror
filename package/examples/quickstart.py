"""Quick start: two of eight candidate slopes truly vary across clusters."""
from slopemirror import select_random_slopes
from slopemirror.simulate import simulate

designs, responses = simulate(N=150, n=60, K=8, active=(0, 3), slope_var=0.05, het=True, seed=1)
res = select_random_slopes(designs, responses, K=8, q=0.1, seed=1)
print(res.summary())
