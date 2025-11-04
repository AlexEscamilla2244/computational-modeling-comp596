import numpy as np
from numba import njit
from numba.typed import Dict

class ODESolver:
    def __init__(self, func, dr, y, rstop, r):
        """
        Parameters:
            func   : Function with signature func(t, y, material) returning dy/dt.
            dr     : Time step (seconds).
            y      : Initial state vector (converted to a NumPy array).
            rstop  : Stopping time.
            r      : Starting time.
        """
        self.func = func
        self.dr = dr
        self.y = np.array(y, dtype=float)
        self.rstop = rstop
        self.r = r

    def euler(self, material=None):
        f_val = np.array(self.func(self.r, self.y, material)) if material is not None else np.array(self.func(self.r, self.y))
        y_new = self.y + self.dr * f_val
        self.r += self.dr
        self.y = y_new
        return self.y, self.r

    def improved_euler(self, material=None):
        f_initial = np.array(self.func(self.r, self.y, material)) if material is not None else np.array(self.func(self.r, self.y))
        y_predict = self.y + self.dr * f_initial
        f_predict = np.array(self.func(self.r + self.dr, y_predict, material)) if material is not None else np.array(self.func(self.r + self.dr, y_predict))
        y_new = self.y + 0.5 * self.dr * (f_initial + f_predict)
        self.r += self.dr
        self.y = y_new
        return self.y, self.r

    def rk4(self, material=None):
        if material is not None:
            k1 = np.array(self.func(self.r, self.y, material))
            k2 = np.array(self.func(self.r + 0.5 * self.dr, self.y + 0.5 * self.dr * k1, material))
            k3 = np.array(self.func(self.r + 0.5 * self.dr, self.y + 0.5 * self.dr * k2, material))
            k4 = np.array(self.func(self.r + self.dr, self.y + self.dr * k3, material))
        else:
            k1 = np.array(self.func(self.r, self.y))
            k2 = np.array(self.func(self.r + 0.5 * self.dr, self.y + 0.5 * self.dr * k1))
            k3 = np.array(self.func(self.r + 0.5 * self.dr, self.y + 0.5 * self.dr * k2))
            k4 = np.array(self.func(self.r + self.dr, self.y + self.dr * k3))
        y_new = self.y + (self.dr / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        self.r += self.dr
        self.y = y_new
        return self.y, self.r

    def rk4_numba(self, material=None):
        if material is not None and isinstance(material, dict):
            if self._numba_material is None:
                self._numba_material = Dict()
                for k, v in material.items():
                    self._numba_material[k] = v
            nb_material = self._numba_material
        else:
            nb_material = material


        current_r = self.r
        current_y = self.y.copy() 
        dr = self.dr
        func = self.func


        if material is not None:
            k1 = func(current_r, current_y, nb_material)
            k2 = func(current_r + 0.5 * dr, current_y + 0.5 * dr * k1, nb_material)
            k3 = func(current_r + 0.5 * dr, current_y + 0.5 * dr * k2, nb_material)
            k4 = func(current_r + dr, current_y + dr * k3, nb_material)
        else:
            k1 = func(current_r, current_y)
            k2 = func(current_r + 0.5 * dr, current_y + 0.5 * dr * k1)
            k3 = func(current_r + 0.5 * dr, current_y + 0.5 * dr * k2)
            k4 = func(current_r + dr, current_y + dr * k3)

    
        y_new = current_y + (dr / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        self.r = current_r + dr
        self.y = y_new
        
        return self.y.copy(), self.r  

    def leapfrog(self, material=None):
       
        total_length = len(self.y)
        half_length = total_length // 2 
        q = self.y[:half_length]
        v = self.y[half_length:]

        if material is not None:
            deriv = np.array(self.func(self.r, self.y, material))
        else:
            np.array(self.func(self.r, self.y))
        
        a = deriv[half_length:]
        v_half = v + 0.5 * self.dr * a
        q_new = q + self.dr * v_half
        
        t_new = self.r + self.dr
        temp_state = np.concatenate((q_new, v_half))

        if material is not None:
            deriv_new = np.array(self.func(t_new, temp_state, material)) 
        else:
            np.array(self.func(t_new, temp_state))
        a_new = deriv_new[half_length:]
        
        v_new = v_half + 0.5 * self.dr * a_new
        
        y_new = np.concatenate((q_new, v_new))
        
        self.r = t_new
        self.y = y_new
        
        return self.y, self.r
    def rk45(self, material=None):
        """
        Single Dormand–Prince (RK45) step of size self.dr.
        Updates self.y and self.r, and returns (y, r, err).
        """
        h = self.dr
        r0, y0 = self.r, self.y

        # Dormand–Prince coefficients
        c2, c3, c4, c5, c6, c7 = 1/5,   3/10,  4/5,   8/9, 1.0, 1.0
        a21 = 1/5
        a31, a32 = 3/40, 9/40
        a41, a42, a43 = 44/45, -56/15, 32/9
        a51, a52, a53, a54 = 19372/6561, -25360/2187, 64448/6561, -212/729
        a61, a62, a63, a64, a65 = 9017/3168, -355/33, 46732/5247, 49/176, -5103/18656
        a71, a72, a73, a74, a75, a76 = 35/384, 0, 500/1113, 125/192, -2187/6784, 11/84

        b_high = np.array([35/384,    0, 500/1113, 125/192,   -2187/6784,   11/84, 0])
        b_low  = np.array([5179/57600, 0, 7571/16695, 393/640, -92097/339200, 187/2100, 1/40])

        # helper to call func with or without material
        def f(r, y):
            if material is not None:
                return np.array(self.func(r, y, material))
            else:
                return np.array(self.func(r, y))

        k1 = f(r0, y0)
        k2 = f(r0 + c2*h, y0 + h*(a21*k1))
        k3 = f(r0 + c3*h, y0 + h*(a31*k1 + a32*k2))
        k4 = f(r0 + c4*h, y0 + h*(a41*k1 + a42*k2 + a43*k3))
        k5 = f(r0 + c5*h, y0 + h*(a51*k1 + a52*k2 + a53*k3 + a54*k4))
        k6 = f(r0 + c6*h, y0 + h*(a61*k1 + a62*k2 + a63*k3 + a64*k4 + a65*k5))
        k7 = f(r0 + c7*h, y0 + h*(a71*k1 + a72*k2 + a73*k3 + a74*k4 + a75*k5 + a76*k6))

        # high (5th) and low (4th) solutions
        y_high = y0 + h * (
            b_high[0]*k1 + b_high[1]*k2 + b_high[2]*k3 +
            b_high[3]*k4 + b_high[4]*k5 + b_high[5]*k6
        )
        y_low  = y0 + h * (
            b_low[0]*k1  + b_low[1]*k2  + b_low[2]*k3 +
            b_low[3]*k4  + b_low[4]*k5  + b_low[5]*k6 +
            b_low[6]*k7
        )

        err = y_high - y_low
        
        self.y = y_high
        self.r = r0 + h

        return self.y, self.r, err
