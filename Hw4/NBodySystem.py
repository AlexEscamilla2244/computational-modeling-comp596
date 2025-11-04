import numpy as np
from numba import njit, float64, int64
from numba.typed import List
import timeit
from astro_constants import G, M_sun, M_earth, AU, one_year, one_pc

class NBodySystem:
    def __init__(self, bodies, epsilon):
        """
        Represents an isolated N-body gravitational system.
        
        Parameters:
            bodies  : A list of Body objects.
            epsilon : Softening parameter to avoid singularities.
        """
        self.bodies = bodies
        self.epsilon = epsilon
        self._positions_cache = None
        self._masses_cache = None

    def _update_cache(self):
        """Update cached arrays for Numba acceleration"""
        self._positions_cache = np.concatenate([body.position for body in self.bodies])
        self._masses_cache = np.array([body.mass for body in self.bodies])

    @staticmethod
    @njit
    def _compute_accelerations_numba(positions, masses, epsilon, G):
        """
        Numba-accelerated acceleration computation.
        
        Parameters:
            positions : Flat array of positions (x1,y1,z1,x2,y2,z2,...)
            masses    : Array of masses
            epsilon   : Softening parameter
            G         : Gravitational constant
        """
        N = len(masses)
        accelerations = np.zeros((N, 3))
        
        for i in range(N):
            for j in range(N):
                if i == j:
                    continue
                    
                # Get positions
                pos_i = positions[i*3 : (i+1)*3]
                pos_j = positions[j*3 : (j+1)*3]
                
                # Compute separation vector
                r_vec = pos_j - pos_i
                # Compute squared distance with softening
                dist_sq = r_vec[0]**2 + r_vec[1]**2 + r_vec[2]**2 + epsilon**2
                # Compute acceleration contribution
                inv_dist_3 = dist_sq ** (-1.5)
                acc = G * masses[j] * r_vec * inv_dist_3
                accelerations[i, 0] += acc[0]
                accelerations[i, 1] += acc[1]
                accelerations[i, 2] += acc[2]
        
        return accelerations

    def compute_accelerations(self, use_numba=False):
        """
        Compute gravitational accelerations on each body.
        
        Parameters:
            use_numba : Whether to use the Numba-accelerated version (default: True)
        
        Returns:
            A NumPy array of shape (N, 3) with the acceleration vectors.
        """
        if use_numba:
            if self._positions_cache is None or self._masses_cache is None:
                self._update_cache()
            return self._compute_accelerations_numba(
                self._positions_cache,
                self._masses_cache,
                self.epsilon,
                G
            )
        else:
            N = len(self.bodies)
            accelerations = np.zeros((N, 3))
        
            for i in range(N):
                for j in range(N):
                    if i == j:
                        continue
                    r_vec = self.bodies[j].position - self.bodies[i].position
                    dist_sq = np.dot(r_vec, r_vec) + self.epsilon**2
                    acc = G * self.bodies[j].mass * r_vec / (dist_sq ** 1.5)
                    accelerations[i] += acc
            return accelerations

    def kinetic_energy(self):
        """
        Compute total kinetic energy of the system.
        """
        T = 0.0
        for body in self.bodies:
            T += 0.5 * body.mass * np.dot(body.velocity, body.velocity)
        return T


    def potential_energy(self):
        """
        Compute total gravitational potential energy of the system.
        """
        pe = 0.0
        N = len(self.bodies)
        for i in range(N):
            for j in range(i+1, N):
                # Compute separation vector.
                r_vec = self.bodies[j].position - self.bodies[i].position
                dist = ((r_vec[0]**2 + r_vec[1]**2 + r_vec[2]**2) + self.epsilon**2)**0.5
                pe -= G * self.bodies[i].mass * self.bodies[j].mass / dist
        return pe

    def total_energy(self):
        """
        Compute total energy (kinetic + potential) of the system.
        """
        return self.kinetic_energy() + self.potential_energy()