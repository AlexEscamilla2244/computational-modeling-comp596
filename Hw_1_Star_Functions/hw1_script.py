import numpy as np
import astropy.units as u
from matplotlib import pyplot as plt

def get_speed_of_light():
    c = (3e10) * (u.cm / u.s) # speed of light in cgs units
    return c 
def convert_freq_wavelength(value, return_wavelength=True):
    """""
    Function that converts an input value ( a frequency ) and converts into a wavelength
    if return_wavelength is False it returns the inputted value

    """


    c = get_speed_of_light()

    if return_wavelength == True: # boolean statement to recognize if value is a wavelength
        conversion = (c / (value * u.Hz)).to(u.cm) # formula for solving for frequency if wavelength
    

    elif return_wavelength == False: # boolean statement to check if value is a wavelength 
        conversion = (c / (value * u.cm)).to(u.Hz)
    
    return conversion

    def blackbody_function(T_eff, num_points=100, frequency=False, ranges = (1e-4,1e-2)):
    """"
    This function takes in a range of values at either wavelength or frquency units at a specific effective temperature 
    and then returns a blakbody array at the given range

    """
    k = 1.4e-16
    h = 6.6e-27
    c = (get_speed_of_light()).value
    value_range = np.linspace(ranges[0], ranges[1], num_points)

    if ranges[0] > ranges[1]:
        print("error: minimum range is bigger than maximum range")
    else:
        print("calculating black body")
        blackbody = []
        if frequency == True:
        
            for i in range(len(value_range)):
        
                numerator = (2 * h * (i**3))
                denominator = ((c**2) * (np.exp((h*i)/(k*T_eff)) - 1))

                if denominator == 0:
                    blackbody_body_values = np.nan
                else:
                    black_body_values = numerator / denominator

                blackbody.append(black_body_values)
        

        elif frequency == False:
            for i in range(len(value_range)):

                numerator = (2 * h * (c**2))
                denominator = ((i**5) * (np.exp((h*c)/(i*k*T_eff)) - 1))
                
                if denominator == 0:
                    blackbody_body_values = np.nan
                else:
                    black_body_values = numerator / denominator
                    
                blackbody.append(black_body_values)

        
    
    return blackbody, value_range


  