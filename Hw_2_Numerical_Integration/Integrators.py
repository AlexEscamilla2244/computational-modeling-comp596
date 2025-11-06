class Integrators:
    """
    A class that uses various numerical integration methods.
    
    Attributes:
        func (callable): The function to integrate.
        a (float): The lower bound of integration.
        b (float): The upper bound of integration.
        N (int): The number of subintervals 
    """
    
    def __init__(self, func, a, b, N):
        """
        Initialize the integrator with the function and integration bounds.
        
        Parameters:
            func: The function to integrate.
            a (float): The lower bound of integration.
            b (float): The upper bound of integration.
            N (int): The number of subintervals 
        """
        self.func = func
        self.a = a
        self.b = b
        self.N = N

    def rectangle_rule(self):
        """
        Approximate the integral of self.func from self.a to self.b 
        using the rectangle rule.
        
        Returns:
            float: The approximate integral value.
        """
        delta_x = (self.b - self.a) / self.N 
        total = 0
        for i in range(self.N):
            x_i = self.a + i * delta_x
            total += self.func(x_i) * delta_x
        return total

    def trapezoid_rule(self):
        """
        Approximate the integral of self.func from self.a to self.b 
        using the trapezoidal rule.
        
        Returns:
            float: The approximate integral value.
        """
        delta_x = (self.b - self.a) / self.N 
        total = 0
        for i in range(self.N):
            x_i = self.a + i * delta_x 
            x_i_plus_one = self.a + (i + 1) * delta_x
            total += (self.func(x_i) + self.func(x_i_plus_one)) * (delta_x * 0.5)
        return total

    def simpsons_rule(self):
        """
        Approximate the integral of self.func from self.a to self.b 
        using Simpson's rule.
    
        Returns:
        float: The approximate integral value.
        """
        delta_x = (self.b - self.a) / self.N
        total = 0 
        for i in range(self.N):
            x_i = self.a + i * delta_x 
            x_i_plus_one = self.a + (i + 1) * delta_x
            total += (delta_x / 6) * (self.func(x_i) + 4 * self.func((x_i + x_i_plus_one) / 2) + self.func(x_i_plus_one))
    
        return total


