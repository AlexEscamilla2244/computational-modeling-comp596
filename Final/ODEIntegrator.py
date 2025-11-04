import numpy as np
import ODESolver

class ODEIntegrator:
    def __init__(self, func, dr, y, rstop, r, method="rk4", material=None):
        """
        Initialize the ODEIntegrator.

        Parameters:
            func    : Derivative function func(r, y[, material])
            dr      : Initial step size in r.
            y       : Initial state vector.
            rstop   : Final value of r at which to stop.
            r       : Starting value of r.
            method  : "euler", "improved_euler", "rk4", "rk4_numba",
                      "leapfrog", or "rk45".
            material: Optional extra parameter passed to func.
        """
        self.solver   = ODESolver.ODESolver(func, dr, y, rstop, r)
        self.method   = method.lower()
        self.material = material

    def integrate(self, tol=1e-6, safety=0.9):
        """
        Run the integration.

        Returns:
            t_values: Array of r (ln M) values.
            y_values: Array of state vectors (ln R).
        """
        if self.method == "rk45":
            return self._integrate_adaptive(tol=tol, safety=safety)

        t_values = [self.solver.r]
        y_values = [self.solver.y.copy()]

        while self.solver.r < self.solver.rstop:
            if   self.method == "euler":
                y_new, t_new = self.solver.euler(self.material)
            elif self.method == "improved_euler":
                y_new, t_new = self.solver.improved_euler(self.material)
            elif self.method == "rk4":
                y_new, t_new = self.solver.rk4(self.material)
            elif self.method == "rk4_numba":
                y_new, t_new = self.solver.rk4_numba(self.material)
            elif self.method == "leapfrog":
                y_new, t_new = self.solver.leapfrog(self.material)
            else:
                raise ValueError(f"Unknown method '{self.method}'")

            t_values.append(t_new)
            y_values.append(y_new.copy())

        return np.array(t_values), np.vstack(y_values)

    def _integrate_adaptive(self, tol, safety):
        """
        Adaptive integration using embedded RK45.
        Returns only t_values, y_values (error is used internally).
        """
        t_values = [self.solver.r]
        y_values = [self.solver.y.copy()]

        while self.solver.r < self.solver.rstop:
            h = self.solver.dr
            
            if self.solver.r + h > self.solver.rstop:
                h = self.solver.rstop - self.solver.r
                self.solver.dr = h


            y_high, t_new, err = self.solver.rk45(self.material)
            err_norm = np.linalg.norm(err, ord=np.inf)

            if err_norm <= tol:

                self.solver.y = y_high
                self.solver.r = t_new
                t_values.append(t_new)
                y_values.append(y_high.copy())
                self.solver.dr = safety * h * (tol/err_norm)**0.2
            else:
       
                self.solver.dr = safety * h * (tol/err_norm)**0.25
            

        return np.array(t_values), np.vstack(y_values)
