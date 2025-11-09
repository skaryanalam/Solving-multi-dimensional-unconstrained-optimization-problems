"""
Problem 9: Solving multi dimensional unconstrained optimization problems
-----------------------------------------------------------------------
Implements:
- Steepest Descent (with Armijo backtracking line search)
- Newton's Method (with damping fallback)
- Nonlinear Conjugate Gradient (Polak–Ribiere+)
- Rosenbrock Coordinate Search

Includes plotting and tabular reporting utilities.

Dependencies: numpy, matplotlib, pandas

Usage: Run as a script or import into Jupyter notebook.
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


# -------------------- helpers: numeric gradient & Hessian --------------------
def approx_grad(f, x, eps=1e-8):
    x = np.asarray(x, dtype=float)
    n = x.size
    g = np.zeros(n)
    for i in range(n):
        dx = np.zeros(n)
        dx[i] = eps
        g[i] = (f(x + dx) - f(x - dx)) / (2 * eps)
    return g

def approx_hess(f, x, eps=1e-5):
    x = np.asarray(x, dtype=float)
    n = x.size
    H = np.zeros((n, n))
    for i in range(n):
        ei = np.zeros(n); ei[i] = 1.0
        for j in range(i, n):
            ej = np.zeros(n); ej[j] = 1.0
            f_pp = f(x + eps*ei + eps*ej)
            f_pm = f(x + eps*ei - eps*ej)
            f_mp = f(x - eps*ei + eps*ej)
            f_mm = f(x - eps*ei - eps*ej)
            H[i, j] = (f_pp - f_pm - f_mp + f_mm) / (4 * eps**2)
            H[j, i] = H[i, j]
    return H

# -------------------- line search: backtracking Armijo --------------------
def backtracking_line_search(f, grad_f, x, p, alpha0=1.0, rho=0.5, c=1e-4, max_iters=50):
    alpha = alpha0
    fx = f(x)
    g = grad_f(x)
    gp = np.dot(g, p)
    if gp >= 0:
        return 1e-6
    for _ in range(max_iters):
        x_new = x + alpha * p
        if f(x_new) <= fx + c * alpha * gp:
            return alpha
        alpha *= rho
    return alpha

# -------------------- optimization algorithms --------------------
def steepest_descent(f, grad_f, x0, tol=1e-6, max_iter=2000):
    x = np.array(x0, dtype=float)
    path = [x.copy()]; fs = [f(x)]; grads = [grad_f(x)]
    for _ in range(max_iter):
        g = grad_f(x)
        if np.linalg.norm(g) < tol:
            break
        p = -g
        alpha = backtracking_line_search(f, grad_f, x, p)
        x = x + alpha * p
        path.append(x.copy()); fs.append(f(x)); grads.append(grad_f(x))
    return {"name":"Steepest Descent","x":x,"path":np.array(path),"fs":np.array(fs),"grads":np.array(grads),"iters":len(path)-1}

def newton_method(f, grad_f, hess_f, x0, tol=1e-6, max_iter=200):
    x = np.array(x0, dtype=float)
    path = [x.copy()]; fs = [f(x)]; grads = [grad_f(x)]
    for _ in range(max_iter):
        g = grad_f(x)
        if np.linalg.norm(g) < tol:
            break
        H = hess_f(x)
        try:
            p = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            p = -g
        alpha = backtracking_line_search(f, grad_f, x, p)
        x = x + alpha * p
        path.append(x.copy()); fs.append(f(x)); grads.append(grad_f(x))
    return {"name":"Newton","x":x,"path":np.array(path),"fs":np.array(fs),"grads":np.array(grads),"iters":len(path)-1}

def conjugate_gradient_pr(f, grad_f, x0, tol=1e-6, max_iter=2000):
    x = np.array(x0, dtype=float)
    g = grad_f(x); d = -g
    path = [x.copy()]; fs = [f(x)]; grads = [g.copy()]
    for k in range(1, max_iter+1):
        if np.linalg.norm(g) < tol:
            break
        alpha = backtracking_line_search(f, grad_f, x, d)
        x_new = x + alpha * d
        g_new = grad_f(x_new)
        beta = max(0, np.dot(g_new, g_new - g) / (np.dot(g,g) + 1e-20))
        d = -g_new + beta * d
        x, g = x_new, g_new
        path.append(x.copy()); fs.append(f(x)); grads.append(g.copy())
        if k % len(x0) == 0:
            d = -g
    return {"name":"Conjugate Gradient (PR+)","x":x,"path":np.array(path),"fs":np.array(fs),"grads":np.array(grads),"iters":len(path)-1}

def rosenbrock_coordinate_search(f, x0, init_delta=0.5, tol=1e-6, max_iter=500):
    x = np.array(x0, dtype=float); n = x.size
    deltas = np.ones(n) * init_delta
    path = [x.copy()]; fs = [f(x)]; grads = [approx_grad(f, x)]
    for _ in range(max_iter):
        x_old = x.copy(); improved = False
        for i in range(n):
            ei = np.zeros(n); ei[i] = 1.0
            f0 = f(x)
            if f(x + deltas[i]*ei) < f0:
                x = x + deltas[i]*ei; improved=True
            elif f(x - deltas[i]*ei) < f0:
                x = x - deltas[i]*ei; improved=True
        path.append(x.copy()); fs.append(f(x)); grads.append(approx_grad(f, x))
        if not improved:
            deltas *= 0.5
        else:
            pattern = x - x_old
            if f(x + pattern) < f(x):
                x = x + pattern
                path.append(x.copy()); fs.append(f(x)); grads.append(approx_grad(f, x))
        if np.max(deltas) < tol:
            break
    return {"name":"Rosenbrock Coordinate Search","x":x,"path":np.array(path),"fs":np.array(fs),"grads":np.array(grads),"iters":len(path)-1}

# -------------------- plotting & reporting --------------------
def plot_contour_with_paths(f, methods_results, bounds=None, levels=50):
    all_points = np.vstack([res["path"] for res in methods_results])
    if bounds is None:
        xmin, ymin = np.min(all_points, axis=0) - 0.5
        xmax, ymax = np.max(all_points, axis=0) + 0.5
    else:
        (xmin,xmax),(ymin,ymax) = bounds
    xs = np.linspace(xmin, xmax, 300); ys = np.linspace(ymin, ymax, 300)
    X, Y = np.meshgrid(xs, ys)
    Z = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Z[i,j] = f([X[i,j], Y[i,j]])
    plt.figure(figsize=(7,6)); plt.contour(X, Y, Z, levels=levels)
    for res in methods_results:
        P = res["path"]; plt.plot(P[:,0], P[:,1], marker='o', label=res["name"])
    plt.xlabel("x"); plt.ylabel("y"); plt.legend(); plt.grid(True)
    plt.title("Contour + paths"); plt.show()

def plot_convergence(methods_results):
    plt.figure(figsize=(6,4))
    for res in methods_results:
        plt.plot(res["fs"], label=res["name"])
    plt.yscale('log'); plt.xlabel("Iteration"); plt.ylabel("f(x)")
    plt.title("Convergence (log scale)"); plt.legend(); plt.grid(True)
    plt.show()

def summarize_methods(methods_results):
    rows = []
    for res in methods_results:
        rows.append({
            "method": res["name"],
            "iterations": res["iters"],
            "final_x": np.round(res["x"],6),
            "final_f": float(np.round(res["fs"][-1],12)),
            "grad_norm": float(np.round(np.linalg.norm(res["grads"][-1]),12))
        })
    return pd.DataFrame(rows)


# -------------------- Example usage --------------------
def rosenbrock(x):
    return (1.0 - x[0])**2 + 100.0*(x[1] - x[0]**2)**2

def rosenbrock_grad(x):
    dx = -2*(1 - x[0]) - 400*x[0]*(x[1] - x[0]**2)
    dy = 200*(x[1] - x[0]**2)
    return np.array([dx, dy])

def rosenbrock_hess(x):
    h11 = 2 - 400*(x[1] - x[0]**2) + 800*x[0]**2
    h12 = -400*x[0]; h22 = 200
    return np.array([[h11, h12],[h12, h22]])

if __name__ == "__main__":
    x0 = [-1.2, 1.0]
    res_sd = steepest_descent(rosenbrock, rosenbrock_grad, x0)
    res_newton = newton_method(rosenbrock, rosenbrock_grad, rosenbrock_hess, x0)
    res_cg = conjugate_gradient_pr(rosenbrock, rosenbrock_grad, x0)
    res_rosen = rosenbrock_coordinate_search(rosenbrock, x0)
    methods = [res_sd, res_newton, res_cg, res_rosen]
    print(summarize_methods(methods))
    plot_contour_with_paths(rosenbrock, methods)
    plot_convergence(methods)
