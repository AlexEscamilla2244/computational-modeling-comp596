import numpy as np
import astropy.units as u
from matplotlib import pyplot as plt
from math import pi
import astro_constants as astro
import importlib
importlib.reload(astro);

def get_speed_of_light():
    """
    Returns the speed of light in CGS units as an astropy Quantity.
    """
    c = (3e10) * (u.cm / u.s)  # speed of light in cgs units
    return c 

def convert_freq_wavelength(value, return_wavelength=True):
    """
    Converts a given value between frequency and wavelength.
    
    Parameters:
        value (float or Quantity): The input frequency (if return_wavelength is True) in Hz 
                                   or wavelength (if return_wavelength is False) in cm.
        return_wavelength (bool): 
            - True: Treat the input value as a frequency and convert to wavelength (cm).
            - False: Treat the input value as a wavelength and convert to frequency (Hz).

    Returns:
        Quantity: Converted value with appropriate units.
    
    """
    c = get_speed_of_light()

    if return_wavelength == True:  # Convert frequency (Hz) to wavelength (cm)
        conversion = (c / (value * u.Hz)).to(u.cm)
    elif return_wavelength == False:  # Convert wavelength (cm) to frequency (Hz)
        conversion = (c / (value * u.cm)).to(u.Hz)
    
    return conversion

def blackbody_function(T_eff, num_points=100, frequency=False, ranges=(1e-4, 1e-2)):
    """
    Computes blackbody radiation values over a specified range for a given effective temperature.
    
    Parameters:
        T_eff (float): Effective temperature in Kelvin.
        num_points (int): Number of points to generate in the used array.
        frequency (bool): 
            - True: Interpret range values as frequencies (Hz) and compute blackbody values accordingly.
            - False: Interpret range values as wavelengths (cm) and compute blackbody values accordingly.
        ranges (tuple): A tuple (min, max) defining the range of values in cm (if frequency is False) 
                        or Hz (if frequency is True).
    
    Returns:
        tuple: np.arrays of blackbody radiation values, corresponding range values (in either wavelength or frequency)
    
    Notes:
        - If the minimum range is greater than or equal to the maximum, an error message is printed.
    """
    # Constants in CGS units
    k = astro.k_B    # Boltzmann constant in erg/K
    h = astro.h      # Planck's constant in erg*s 
    c = get_speed_of_light().value  # speed of light as a number in cm/s

    # Create an array of values from the specified range
    value_range = np.linspace(ranges[0], ranges[1], num_points)
    if ranges[0] >= ranges[1]:
        print("error: minimum range is bigger than maximum range")
    else:
        print("Successfully calculated corresponding black body values")
        blackbody = []
    
        if frequency == True:
            for freq in value_range:
                numerator = 2 * h * (freq**3)
                denominator = (c**2) * (np.exp((h * freq) / (k * T_eff)) - 1)
                if denominator == 0:
                    value = np.nan
                else:
                    value = numerator / denominator
                blackbody.append(value)
        elif frequency == False:
            for lam in value_range:
                numerator = 2 * h * (c**2)
                denominator = (lam**5) * (np.exp((h * c) / (lam * k * T_eff)) - 1)
                if denominator == 0:
                    value = np.nan
                else:
                    value = numerator / denominator
                blackbody.append(value)

    return np.array(blackbody), value_range

def make_simple_plot(x, y, xlabel=None, ylabel=None, title=None,
                     loglog=False, logx=False, logy=False,
                     save_fig=False, figname=None, normalized_y=False,
                     label=None, color=None, ax=None):
    """
    Creates and displays a simple plot of x vs. y.
    
    Parameters:
        x (array): x-axis values.
        y (array): y-axis values.
        xlabel (str, optional): Label for the x-axis.
        ylabel (str, optional): Label for the y-axis.
        title (str, optional): Title for plot.
        loglog (bool): If True, plot on log-log scales.
        logx (bool): If True, plot with a logarithmic x-axis.
        logy (bool): If True, plot with a logarithmic y-axis.
        save_fig (bool): If True, save the figure to a file.
        figname (str): Filename to save the figure as.
        normalized_y (bool): If True, normalize y by its maximum value (normalize to equal 1).
        label (str): Label for the data series (for legend).
        color (str): Color for the plot.
        ax: An existing axes to plot on.
    """

    created_fig = False
    if ax is None:
        fig, ax = plt.subplots(figsize=(10,6))
        created_fig = True


    if normalized_y:
        y_vals = y / np.max(y)
    else:
        y_vals = y

    
    if loglog:
        ax.loglog(x, y_vals, label=label, c=color)
    elif logx:
        ax.semilogx(x, y_vals, label=label, c=color)
    elif logy:
        ax.semilogy(x, y_vals, label=label, c=color)
    else:
        ax.plot(x, y_vals, label=label, c=color)


    if label:
        ax.legend()

    
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    
    ax.grid()

 
    if save_fig:
        if figname:
            plt.savefig(figname)
        else:
            print('No figname provided, figure saved as "test_plot.png"')
            plt.savefig('test_plot.png')
    
    if created_fig:
        plt.show()



def wiens_law(Teff, return_type='wavelength'):
    """
    Computes the peak wavelength of the blackbody spectrum for a given effective temperature using Wien's law.
    
    Parameters:
        Teff (float): Effective temperature in Kelvin. (Note: In the docstring, this was previously referred to as T_eff.)
        return_type (str): Specifies the type of value to return. Currently, only 'wavelength' is supported.
    
    Returns:
        float or None: The peak wavelength in cm if return_type is 'wavelength'; otherwise, None.
    
    Notes:
        - This function currently supports only the 'wavelength' return type.
    """
    # units are in CGS
    b = 0.29  # Wien's displacement constant (cm * Kelvin)

    # Check return_type and compute accordingly
    if return_type == 'wavelength':
        wavelength = b / Teff  # Wien's Law calculation
    else:
        print('Please input correct return type (only "wavelength" is supported)')
        wavelength = None  #Set wavelength to None if return_type is invalid

    return  wavelength * u.cm

def surface_area_sphere(r=1, input_in_solar_units=True):
    """
    Computes the surface area of a sphere in CGS units given a radius.

    Parameters:
        r (float): Radius.
            - If input_in_solar_units is True (default), r is in solar radii.
            - Otherwise, r is assumed to be in centimeters.
        input_in_solar_units (bool): 
            - True (default): r is in solar radii and will be converted to centimeters.
            - False: r is already in centimeters.
    
    Returns:
        float: Surface area in cm**2.
    """
   
    if input_in_solar_units == True:
        conversion_cgs = r * astro.R_sun  # Convert from solar radius to centimeters
    else:
        conversion_cgs = r  # r is already in centimeters
    return 4 * pi * conversion_cgs ** 2 * u.cm**2 


def stefan_boltzmann_law_flux(Teff=5800.0):
    """
    Computes the flux from a blackbody using the Stefan-Boltzmann law at a given effective temperature.

    Parameters:
        Teff (float): Effective temperature in Kelvin (default is 5800 K).

    Returns:
        float: Flux in erg/(cm**2 s).
    """
    return astro.sigma * Teff** 4 * u.erg/(u.cm**2 * u.s)


def luminosity_of_blackbody(r=1.0, T_eff=5800, input_in_solar_units=True):
    """
    Calculates the luminosity of a blackbody star given a radius and effective temperature.

    Parameters:
        r (float): 
            - If input_in_solar_units is True (default), r is in solar radii.
            - Otherwise, r is assumed to be in centimeters.
        T_eff (float): Effective temperature in Kelvin (default is 5800 K).
        input_in_solar_units (bool):
            - True (default): r is provided in solar units and will be converted to CGS.
            - False: r is assumed to be in CGS units.
    
    Returns:
        float: Luminosity in erg/s.
    """

    if input_in_solar_units == True:
        SA = surface_area_sphere(r, input_in_solar_units=True)
        F = stefan_boltzmann_law_flux(T_eff)
    elif input_in_solar_units == False:
        SA = surface_area_sphere(r, input_in_solar_units=False)
        F = stefan_boltzmann_law_flux(T_eff)

    return F * SA 


def T_eff_function_Lum_Radius(r=1.0, L=1.0, input_in_solar_units=True):
    """
    Computes the effective temperature of a star given its radius and luminosity 
    using the inverse of the Stefan-Boltzmann law.
    
    Parameters:
        r (float): 
            - If input_in_solar_units is True (default), the radius in solar radii.
            - Otherwise, the radius in centimeters.
        L (float): 
            - If input_in_solar_units is True (default), the luminosity in solar luminosities.
            - Otherwise, the luminosity in erg/s.
        input_in_solar_units (bool): 
            - True (default): Interpret r and L as solar units and convert to CGS.
            - False: Assume r and L are already provided in CGS units.
    
    Returns:
        float: Effective temperature in Kelvin 
    """
    boltzmann_constant = astro.sigma  # Stefan–Boltzmann constant in CGS units
    if input_in_solar_units:
        conversion_r_cgs = r * astro.R_sun  # Convert from solar radii to centimeters
        conversion_l_cgs = L * astro.L_sun   # Convert from solar luminosities to erg/s
    else:
        conversion_r_cgs = r  # Assume r is already in centimeters
        conversion_l_cgs = L  # Assume L is already in erg/s

    numerator = conversion_l_cgs
    denominator = 4 * pi * boltzmann_constant * conversion_r_cgs ** 2
    value = numerator / denominator
    return value ** (1/4) * u.Kelvin

def Radius_function_L_Teff(L=1.0, Teff = 5800, input_in_solar_units=True):
    """
    Computes the radius of a star as a function of effective temperature and luminosity,
    by rearranging the Stefan-Boltzmann law for radius.

    Parameters:
        Teff (float): Effective temperature in Kelvin (default 5800 K).
        L (float):
            - If input_in_solar_units is True (default), L is in solar luminosities.
            - Otherwise, L is assumed to be in CGS units (erg/s).
        input_in_solar_units (bool):
            - True (default): Interpret L as solar luminosities and convert to erg/s.
            - False: Assume L is already provided in CGS units.

    Returns:
        float: Stellar radius in centimeters
    """
    boltzman_constant = astro.sigma  # Stefan–Boltzmann constant in CGS units
    if input_in_solar_units:
        conversion_l_cgs = L * astro.L_sun  # Convert luminosity from solar units to erg/s
    else:
        conversion_l_cgs = L  # L is already in CGS units

    numerator = conversion_l_cgs
    denominator = 4 * pi * boltzman_constant * Teff ** 4
    array = numerator / denominator
    return np.sqrt(array) * u.cm

