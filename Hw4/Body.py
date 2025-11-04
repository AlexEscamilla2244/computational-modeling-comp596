import numpy as np
from astro_constants import G, M_sun, M_earth, AU, one_year, one_pc
class Body:
    def __init__(self, mass, position, velocity, Rho = 0.0):
        """
        Represents a single body in an N-body simulation.
        
        Parameters:
            mass     : Mass of the body.
            position : Initial position as a list or array [x, y, z].
            velocity : Initial velocity as a list or array [vx, vy, vz].
        """
        self.mass = mass
        self.position = np.array(position, dtype=float)
        self.velocity = np.array(velocity, dtype=float)
        self.rho = Rho