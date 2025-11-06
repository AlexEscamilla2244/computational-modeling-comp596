class Material:
    def __init__(self, rho0, c, n):
        """
        Initialize a material with its equation-of-state parameters in CGS units.
        
        Parameters:
            rho0 : Baseline density (g/cm^3)
            c    : Coefficient for the pressure term (adjusted to CGS; g/cm^3 (dyne/cm^2)^{-n})
            n    : Exponent for the pressure term
        """
        self.rho0 = rho0
        self.c = c
        self.n = n

    def density(self, P):
        """
        Compute density from pressure using:
            ρ(P) = ρ₀ + c * P^n.
        Pressure P is in dyne/cm^2.
        """
        return self.rho0 + self.c * (P ** self.n)