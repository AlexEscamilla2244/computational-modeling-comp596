class RootFinding:
    def __init__(self, func, a, b, tol, df=None, x0=None, max_iter=100):
        """
        Initialize the root finding object with the function, bounds, and desired tolerance.
        
        Parameters:
            func: The function for which the root is to be found.
            a (float): The lower bound for the bisection or secant method.
            b (float): The upper bound for the bisection or secant method.
            tol (float): The tolerance for convergence.
            df (callable, optional): The derivative of func (required for Newton's method).
            x0 (float, optional): Initial guess for Newton's method.
            max_iter (int): Maximum iterations for iterative methods.


        Returns (tuple): Root Finding approximation and number of iterations
        """

        
        self.func = func
        self.a = a
        self.b = b
        self.tol = tol
        self.df = df  # Required for newton
        self.x0 = x0  # Required for newton
        self.max_iter = max_iter

    def bisection(self):
        a, b = self.a, self.b
        iters = 0
        if self.func(a) * self.func(b) >= 0:
            raise ValueError("Function must have different signs at a and b.")
        while abs(b - a) > self.tol:
            iters += 1
            mid_point = (a + b) / 2.0
            if abs(self.func(mid_point)) < self.tol:
                return mid_point, iters
            elif self.func(a) * self.func(mid_point) < 0:
                b = mid_point
            else:
                a = mid_point
        return (a + b) / 2.0, iters

    def newton(self):
        if self.df is None or self.x0 is None:
            raise ValueError("Newton's method requires an initial guess (x0) and a derivative (df).")
        x = self.x0
        iters = 0
        for i in range(self.max_iter):
            iters += 1
            dfx = self.df(x)
            if abs(dfx) < 1e-12:
                raise ValueError("Derivative is too small; no convergence.")
            x_new = x - self.func(x) / dfx
            if abs(x_new - x) < self.tol:
                return x_new, iters
            x = x_new
        return x, iters

    def secant(self):
        x0, x1 = self.a, self.b  # Using the intervals as initial guesses
        iters = 0
        for i in range(self.max_iter):
            iters += 1
            f_x0 = self.func(x0)
            f_x1 = self.func(x1)
        # If the difference in function values is too small, use the midpoint (prevents dividing by small number ~ zero) 
            if abs(f_x1 - f_x0) < 1e-12:
                x2 = (x0 + x1) / 2.
            else:
                x2 = x1 - f_x1 * (x1 - x0) / (f_x1 - f_x0)
            if abs(x2 - x1) < self.tol:
                return x2, iters
            x0, x1 = x1, x2
        return x1, iters
