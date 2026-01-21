#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on July 2024

@author: Arnaud Breillad

This program is used to analyze synthetic DEM, in particular with 1d slices

Figures 2.1 in the Rapport_de_stage.pdf + calculates coefficients of the tables 
in figure 2.12 + other figure not included in the report:  study1d_mntsynth 
and graph_compare_resampling, which are functions for obtaining graphs following 
a 2D section of the DEM
"""

# =============================================================================
# # -- IMPORTS -- #
# =============================================================================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams["image.interpolation"] = "none" 

import xdem
from scipy.ndimage import gaussian_filter1d
from scipy.signal import argrelextrema
from matplotlib.colors import LinearSegmentedColormap, Normalize 

import CorrectionMNEv6 as cr_dem

import matplotlib.colors as mcolors

import matplotlib.ticker as ticker

import matplotlib as mpl
mpl.use('Agg')
fig_dir = "/home/atom/ongoing/collabs/resolution_bias_Brun/from_surf_halfpixel"
os.makedirs(fig_dir, exist_ok=True)
SAVEFIG = True

# Creation of the truncated 'afmhot' colormap
original_cmap = plt.cm.afmhot_r
afmhot_truncated = mcolors.LinearSegmentedColormap.from_list(
    'afmhot_truncated', original_cmap(np.linspace(0.2, 1, 256))
)
# =============================================================================
# # -- FUNCTIONS -- #
# =============================================================================

def wave_1d (x,y,a,b,c):
    """
    Computes a 1D wave function.

    Parameters:
    x (float): The x-coordinate or input value.
    y (float): Unused parameter in this function.
    a (float): Amplitude of the wave.
    b (float): Frequency of the sin function.
    c (float): Exponential decay rate.

    Returns:
    float: Result of the wave equation: a * sin(b * x) * exp(c * x).
    """
    return a*np.sin((x)*b)*np.exp(c* (x))

def wave_2d (x,y,a,b,c):
    return a*np.sin((x)*b)*np.exp(c* (y+x))

def wave_3d (x,y,a,b,c):
    return a * np.sin(b * np.sqrt(x**2 + y**2)) * np.exp(c * (x))+y**2/1000-x

def polynome_1d(x,y,a,b,c):
    """
    Computes a 1D polynomial function.

    Parameters:
    x (float): The x-coordinate or input value.
    y (float): Unused parameter in this function.
    a (float): Coefficient affecting the cubic term.
    b (float): Coefficient affecting the square term.
    c (float): Constant offset.

    Returns:
    float: Result of the polynomial equation: x^2/a^3 + x/b^2 + c.
    """
    return x**2/a**3 +x/b**2+c 

def polynome_2d(x,y,a,b,c):
    return (x**2/a**3)+(y**2/b**3)+c

def polynome_2d_deg4(x,y,a,b,c):
    return (x**4/a**7)+(y**4/b**7)+c

def corripio_2004(x,y,a,b,c):
    return(np.cos(x)*np.cos(y)-a*np.sin(b*x)*np.sin(b*y))+c

def generate_synthetic_dem(a,b,c,fig,display=True,res=1,mask_rate=0,ampli_bruit=None, shift_half_pixel=False):
    """
    Generate a synthetic Digital Elevation Model (DEM) based on three coefficients.
    The dem covers an area of 1km² and is projected in UTM over an area near Grenoble.
    Data can be noisy, either by applying a Gaussian filter (ampli_noise) or by 
    masking some pixels of the DEM (mask_rate).
 
    Parameters
    ----------
    a : float
        Coefficient used to generate the surface. 
    b : float
        Coefficient used to generate the surface. 
    c : float
        Coefficient used to generate the surface. 
    fig : str
        Type of figure to generate the DEM. Options include 'wave_1d', 'wave_2d', 'wave_3d', 'polynome_1d',
        'polynome_2d', or 'polynome_2d_deg4'.
    display : bool, optional
        If True, displays the generated DEM plot. Default is True.
    res : int, optional
        Resolution of the generated DEM in meters. Default is 1 meter.
    mask_rate : float, optional
        Proportion of the DEM to mask out, specified as a float between 0 and 1. Default is 0 (no masking).
    ampli_bruit : float or None, optional
        Amplitude of noise to be added to the DEM. If None, no noise is added. Default is None.
 
    Returns
    -------
    DEM : xdem.DEM
        Synthetic digital elevation model generated.
    """
    
    # Generate points in the xy plane
    y = np.linspace(-200, 200, int(1000//res) + 1)
    x = np.linspace(-200, 200, int(1000//res) + 1)

    actual_res = x[1] - x[0]
    if shift_half_pixel:
        x = x + 2*actual_res/5
    x, y = np.meshgrid(x, y)
    
    # Generate surface based on the specified figure type
    if fig == 'wave_1d':
        z = wave_1d(x,y,a,b,c) 
    elif fig == 'wave_2d':
        z = wave_2d(x,y,a,b,c)
    elif fig == 'wave_3d':
        z = wave_3d(x,y,a,b,c)
    elif fig == 'polynome_1d':
        z = polynome_1d(x,y,a,b,c)
    elif fig == 'polynome_2d':
        z = polynome_2d(x,y,a,b,c)
    elif fig== 'polynome_2d_deg4': 
        z = polynome_2d_deg4(x,y,a,b,c)
    elif fig== 'corripio_2004': 
        z = corripio_2004(x,y,a,b,c)
    else :
        print (f"{fig} doesn't exist") # Error for invalid figure types
        return None
    
    # Add noise to the elevation data if specified
    if ampli_bruit is not None :
        z=z+np.random.normal(loc=0, scale=ampli_bruit, size=z.shape) # Add Gaussian noise
        
    # Define the transformation parameters for the DEM : tuple(x_res, 0.0, top_left_x, 0.0, y_res, top_left_y)
    transform = (res,0, 700000, 0,-res, 5700000) 
    crs=32631 # Coordinate Reference System (UTM zone 31N)
    DEM=xdem.DEM.from_array(z, transform, crs)
    # Create a mask for a random portion of the DEM based on the specified mask rate
    mask= np.zeros(z.shape, dtype=bool)
    indices = np.random.choice(np.prod(z.shape),int(np.prod(z.shape)* mask_rate), replace=False)  
    mask.flat[indices] = True
    DEM.set_mask(mask)
    DEM.nodata=-99999  
    
    if display :
                
        fig = plt.figure(figsize=(14,8))

        # 2D display
        ax1 = fig.add_subplot(231)
        ax1.xaxis.set_major_locator(ticker.MultipleLocator(250))
        ax1.yaxis.set_major_locator(ticker.MultipleLocator(250))     
        DEM.plot(ax=ax1,cbar_title='Height (m)',cmap='gist_heat_r')
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')

        # 2D vector slope display
        step = int(100/(res))
        xv = np.linspace(700000, 701000, int(1000//res) + 1)[::step]
        yv = np.linspace(5700000, 5699000, int(1000//res) + 1)[::step]
        
        X, Y = np.meshgrid(xv, yv)
        
        dY,dX = np.gradient(DEM.data.data) # !! np.grad reverse y,x
        θI = np.arctan2(dY,-dX)   
                     
        U  = np.cos(θI)
        V  = np.sin(θI)
    
        ax2 = fig.add_subplot(232)
        ax2.quiver(X, Y, U[::step,::step],V[::step,::step], color="C0")
        ax2.xaxis.set_major_locator(ticker.MultipleLocator(250))
        ax2.yaxis.set_major_locator(ticker.MultipleLocator(250))
        
        # 3D display
        ax3 = fig.add_subplot(133, projection='3d')
        ax3.plot_surface(x, y, z, cmap='gist_heat_r')
        ax3.set_aspect('equal')
        ax3.set_xlabel('X')

        ax3.set_ylabel('Y')
        ax3.set_zlabel('Z')
        
        # slope display
        ax4 = fig.add_subplot(234)
        ax4.xaxis.set_major_locator(ticker.MultipleLocator(250))
        ax4.yaxis.set_major_locator(ticker.MultipleLocator(250))
        slope= xdem.terrain.slope(DEM,resolution=DEM.res)
        slope.plot(ax=ax4,cbar_title='slope (°)',vmin=0,vmax=50,cmap=afmhot_truncated)
       
        # curvature display
        ax5 = fig.add_subplot(235)
        ax5.xaxis.set_major_locator(ticker.MultipleLocator(250))
        ax5.yaxis.set_major_locator(ticker.MultipleLocator(250))
        curvature = xdem.terrain.curvature(DEM)
        curv_data = curvature.data.compressed()     
        curv_cmap = max(abs(np.quantile(curv_data,0.05)),np.quantile(curv_data,0.95))
        curvature.plot(ax=ax5,cbar_title='curvature (100/m)',cmap='RdYlGn',vmin=-curv_cmap,vmax=curv_cmap)
        
        plt.tight_layout() # Adjust spacing between subplots

        if SAVEFIG:
            plt.savefig(os.path.join(fig_dir, "fig1.png"), dpi=400)
        else:
            plt.show()

    return DEM



def compare_2parameters(dem_ref,
                        oversampling_methods,
                        subsampling_methods,
                        terrain_attribute_methods,
                        method_fix,
                        following_a_cut = False,
                        res_factor=4,
                        tpi_size=5,
                        gaussian_filter=False,
                        display=True,
                        colorized=False,
                        transpose=False,
                        dem_low_native=None,
                        title=''):
    """
    Create a DataFrame with all dh (differences in height) after applying each 
    combination of subsampling, oversampling methods and terrain_attribute methods. 
    The DataFrame can contain all the dh values for each pixel along a cut of 
    the DEM, or more simply, the NMAD of the total dh depending on the setting 
    of the following_a_cut parameter.

   Parameters
   ----------
   dem_ref : xdem.DEM
       The reference Digital Elevation Model (DEM).
   subsampling_methods : list of str
       List of resampling methods for creating a low dem by subsampling the reference dem.
       Options may include 'native' which is a dem_low.
   oversampling_methods : list of str
       List of oversampling methods for creating a corrected dem by oversampling the low dem.
   terrain_attribute_methods : list of str
       List of correction methods, the bias predictor in the correction of resolution bias 
       Options may include 'before' (apply before resampling).
   method_fix : str
       Specifies which method to keep fixed ('subsampling', 'oversampling', or 'terrain_attribute').
   following_a_cut : bool, optional
       If True, the comparison will follow a single row (cut) in the DEM for height difference analysis. 
       The results will be expressed as an average of the absolute dh for the entire section.
       If False, the results will be expressed as NMAD of dh. Default is False.
   res_factor : int, optional
       The downsampling factor for the DEM resolution. Default is 4.
   tpi_size : int, optional
       Size of the window used for TPI and tpi_gauss correction. Default is 5.
   gaussian_filter : bool, optional
       Whether to apply a Gaussian filter to prevent alliasing effects of the terrain attributes and 
       elevation differences. This only makes sense if following_a_cut is True. Default is False.
   display : bool, optional
       Whether to display graphs of the results: a colour summary table and 
       a table of graphics superimposing 2D sections of DEMs (if following_a_cut is True). 
       Default is True.
   colorized : bool, optional
       If True, use colorized output in graphs (the graph is showed only if 
       following_a_cut is True). Default is False.
   transpose : bool, optional
       If True, curves will no longer be superimposed by columns rows but by lines.
       Default is False.
   dem_low_native : xdem.DEM, optional
       Precomputed low-resolution DEM to use if 'native' subsampling is selected.
    title : str, optional
        Title for the displayed graphs.
 
   Returns
   -------
   df_dh : pandas.DataFrame
       DataFrame containing the x-coordinates and the differences in height (dh) for each combination of 
       subsampling, oversampling, and terrain attribute methods. If following_a_cut is False, 
       there will be only the NMAD of dh.
       
   df_coef : pandas.DataFrame
       DataFrame containing the mean of the absolute dh for the entire section between different 
       combinations of methods. If following_a_cut is False, this corresponds to df_dh in table form 
   """

    if following_a_cut:
        # Extract x-axis data from the reference DEM
        x_offset = dem_ref.transform[2]
        x_res = dem_ref.transform[0]
        x = np.arange(dem_ref.shape[1])*x_res+x_offset  # x axis = East of dem_er
        row = dem_ref.shape[0]//2 # row of the cut 
        df_dh = pd.DataFrame({'x': x}) # creation of a dataframe to save dh(x) for the entire selection of each sampling_method
    else :
        df_dh = pd.DataFrame({'x': [0]}) # creation of a dataframe to save NMAD of each sampling_method
        
    # Fix the specified method 
    if method_fix=="subsampling":
        subsampling_methods = [subsampling_methods[0]]
        methode_fix_label = f"{method_fix} fixed as {subsampling_methods[0]}"
        method1 = 'over-sampl'
        method2 = 'TerrAttrb'
    elif method_fix=="oversampling":
        oversampling_methods = [oversampling_methods[0]]
        methode_fix_label = f"{method_fix} fixed as {oversampling_methods[0]}"
        method1 = 'sub-sampl'
        method2 = 'TerrAttrb'
    elif method_fix=="terrain_attribute":
        terrain_attribute_methods = [terrain_attribute_methods[0]]
        methode_fix_label = f"{method_fix} fixed as {terrain_attribute_methods[0]}"
        method1 = 'sub-sampl'
        method2 = 'over-sampl'
    
    # Iterate through each combination of subsampling, oversampling, and terrain attribute methods
    for sub in subsampling_methods:
        if sub != 'native':
            dem_subsampling  = dem_ref.reproject(res = dem_ref.res[0]*res_factor, resampling = sub) 
        elif dem_low_native is not None :
            dem_subsampling  = dem_low_native # Use provided native low-resolution DEM
        else :
            print("Error, missing an argument with 'native' !! ") # Error if native DEM is missing
    
        for over in oversampling_methods:
            for method in terrain_attribute_methods:
                if method == "before" :
                    dem_low_corr    = dem_subsampling.reproject(ref = dem_ref, resampling = over)  # projection of the low-resolution DEM on the reference DEM
                    
                else :
                
                    dem_low_corr, terrain_attribute_df, params, df_nmad = cr_dem.correction_terrain_attribute_interv(
                        dem_ref, 
                        dem_subsampling,
                        resampling_method=over, 
                        terrain_attribute_method = method, 
                        print_statistics = False,
                        display_2dbinning=False,
                        display_dhanalyse=False,
                        display_dhmap=False,
                        tpi_size=tpi_size
                        )
                
                dh_aft  = dem_ref - dem_low_corr
                if following_a_cut:
                    vdh_aft = dh_aft.data[row,:] # Get dh values along the specified row
                    
                    if gaussian_filter:
                        vdh_aft = gaussian_filter1d(vdh_aft, sigma=3) 
                        
                else :
                    vdh_aft = xdem.spatialstats.nmad(dh_aft.data) # Get normalized median absolute deviation (nmad)
                
                col_name = f"{sub}-{over}-{method}"
                
                df_dh[col_name] = vdh_aft # Store dh values in the DataFrame
    
    new_col_names = [] # Rename columns based on the fixed method
    for col in df_dh.columns[1:]:
        parts = col.split('-')
        if method_fix == "subsampling":
            new_col_name = f"{parts[1]}-{parts[2]}"
            
        elif method_fix == "oversampling":
            new_col_name = f"{parts[0]}-{parts[2]}"
            
        elif method_fix == "terrain_attribute":
            new_col_name = f"{parts[0]}-{parts[1]}"

        new_col_names.append(new_col_name)
    
    df_dh.columns = ['x'] + new_col_names # Update DataFrame column names
    
    display_coef_corr = False
    if display :
        display_coef_corr = True
        if following_a_cut:
            graph_compare_resampling(df_dh,color=colorized,title=f'{title} - {methode_fix_label}',transpose=transpose)
        
    df_coef = coef_corr(df_dh,display=display_coef_corr,xlabel=method2, ylabel=method1, methode_fix = methode_fix_label)
    
    return df_dh, df_coef






def coef_corr(df_dh,display=True,xlabel='Methode 2', ylabel='Methode 1', methode_fix='??'):
    """
    Calculate the mean absolute height differences for each combination of 
    subsampling/oversampling/terrain_attribute methods. If df_dh doesn't 
    correspond to a 2D section of the DEM, calculate the NMAD of each combination.

    Parameters
    ----------
    df_dh : pandas.DataFrame
        A DataFrame containing x-coordinates and height differences (dh) for each combination 
        of subsampling/oversampling/terrain_attribute methods. If df_dh doesn't 
        correspond to a 2D section of the DEM, DataFrame containing the NMAD of each combination.
        The columns are named in the format 'method1-method2'.
    display : bool, optional
        Whether or not to display the color chart visualizing the correlation coefficients. Default is True.
    xlabel : str, optional
        The label for the x-axis (method 2). Default is 'Method 2'.
    ylabel : str, optional
        The label for the y-axis (method 1). Default is 'Method 1'.
    methode_fix : str, optional
        A string indicating the fixed method (either subsampling, oversampling, or terrain attribute) 
        for which the comparison is being made. Default is '??'.

    Returns
    -------
    df_coef : pandas.DataFrame
        DataFrame with a coefficient of height differences for each combination of method1 
        and method2. The rows are indexed by method1 and the columns are method2.
    """
    
    # !!!!! To code, I've taken the example where we want to make a table whose 
    # rows represent subsampling methods (method1), and columns represent oversampling methods 
    # (method2). Therefore the variable method1 is representated by 'subsampling_methods'
    # and the variable method2 is representated by 'oversampling_methods'
    
    following_a_cut = True
    if df_dh.shape[0]==1:
        following_a_cut=False  # Determines whether we're working with a cut of the DEM or not
    
    # Extract subsampling methods from column names and remove duplicates
    subsampling_methods = [col.split('-')[0] for col in df_dh.columns[1:]]
    subsampling_methods = list(set(subsampling_methods))  # Remove duplicates
    
    # Extract oversampling methods from column names and remove duplicates
    oversampling_methods = [col.split('-')[1] for col in df_dh.columns[1:]]
    oversampling_methods = list(dict.fromkeys(oversampling_methods))


    # Initialize a DataFrame to store the mean absolute differences
    df_coef = pd.DataFrame(index=subsampling_methods, columns=oversampling_methods)
    
    if following_a_cut:
        # Iterate through each column in df_dh (excluding the 'x' column)
        for col in df_dh.columns[1:]:
    
            # Calculate the absolute values of the height differences, excluding edge effects
            df_dh_abs = df_dh[col][20:-20].abs()
            
            # Extract the subsampling and oversampling method names
            sampling_name = col.split('-')
            
            # Calculate the mean of the absolute differences and store it in df_coef
            df_coef.loc[sampling_name[0], sampling_name[1]] = np.mean(df_dh_abs)
            cbar_label='mean(abs(dh(x)))'
            
    else :
        # Iterate through each column in df_dh (excluding the 'x' column)
        for col in df_dh.columns[1:]:
            # retrieves the stored NMAD value
            df_dh_abs = df_dh[col]
            
            # Extract the subsampling and oversampling method names
            sampling_name = col.split('-')
            
            # Store the NMAD in the appropriate cell of df_coef
            df_coef.loc[sampling_name[0], sampling_name[1]] = df_dh_abs[0]
            cbar_label='NMAD of dh (m)'
        
    if display:
    
        # Convert the DataFrame into a numpy array for imshow
        np_coef = df_coef.to_numpy()
        np_coef =np_coef.astype(float)
                
        fig, ax = plt.subplots()
        
        # Display the matrix as an image with imshow
        cax = ax.imshow(np_coef, cmap='Reds',vmax=np.max(np_coef), interp = 'None')
        
        fig.colorbar(cax, label=cbar_label, shrink=0.8)
        
        # Define axis labels
        ticklabels = {'topographic_position_index': 'TPI',
                      'maximum_curvature': 'max-curv',
                      'planform_curvature': 'plan-curv',
                      'profile_curvature': 'pro-curv',
                      'cubic_spline':'cub-spl',
                      'without':'native',
                      'before':'bef_corr'}
        xticklabels = [ticklabels.get(col, col) for col in df_coef.columns]
        yticklabels = [ticklabels.get(idx, idx) for idx in df_coef.index]
        
        ax.set_xticks(np.arange(len(df_coef.columns)))
        ax.set_yticks(np.arange(len(df_coef.index)))
        ax.set_xticklabels(xticklabels,color='C0')
        ax.set_yticklabels(yticklabels,color='C1')
        
        plt.xticks(rotation=45) # Rotate the x-axis labels for better readability
        ax.set_xlabel(xlabel,color='C0', labelpad=15) 
        ax.xaxis.set_label_coords(-0.1, -0.1) 

        plt.ylabel(ylabel,color='C1', labelpad=15)
        plt.title(f"mean(abs(dh)) for each combination of {xlabel}/{ylabel}\n with {methode_fix}",fontweight='bold')
        
        plt.tight_layout()

        if SAVEFIG:
            plt.savefig(os.path.join(fig_dir, "fig2.png"), dpi=400)
        else:
            plt.show()

    return df_coef


    
    

def graph_compare_resampling(df_dh, color=False, transpose=False, title=''):
    """
    Visualizes comparisons 2D sections of the DEM in a table. The line corresponds
    to a method1 (named subsampling_method), the column correspond to a method2
    (named oversampling method in this code). The curves are superimposes to help the
    comparison. It can be superimpose by line or by column.

    Parameters
    ----------
    df_dh : pandas.DataFrame
        DataFrame containing x-coordinates and height differences for various resampling method combinations.
        Columns should be named in the format 'subsampling_method-oversampling_method'.
    color : bool, optional
        If True, applies a color map to the background of subplots based on coefficient values. Default is False.
    transpose : bool, optional
        If True, superimposes curves on the same column, otherwise, superimposes curves on the same line. Default is False.
    title : str, optional
        The title for the entire plot. Default is an empty string.

    Returns
    -------
    None
        Displays a matplotlib plot showing the comparisons.
    """
    # Set the order based on the 'transpose' parameter
    ordre = 1 if transpose else 0

    # Extract subsampling and oversampling methods from column names and remove duplicates
    subsampling_methods  = list(set([col.split('-')[0] for col in df_dh.columns[1:]]))
    oversampling_methods = list(set([col.split('-')[1] for col in df_dh.columns[1:]]))
    
    nb_sub  = len(subsampling_methods)
    nb_over = len(oversampling_methods)
    
    # Lists to facilitate switching based on 'transpose' parameter
    L_nb = [nb_sub, nb_over]
    L_methods = [subsampling_methods, oversampling_methods]
    

    curve_color = 'C0'
    
    # Initialize colormap if 'color' parameter is True
    if color:
        # Calculate coefficients of dh after correction
        coef_df = coef_corr(df_dh)
        curve_color = 'black'
        
        colors = [(1, 1, 1), (1, 0, 0)]  # White to Red colormap
        cmap = LinearSegmentedColormap.from_list('white_red', colors, N=256)
        norm = Normalize(vmin=0, vmax=np.max(coef_df))
    
    # Create subplots
    fig, axes = plt.subplots(nb_sub, nb_over, figsize=(6*nb_over, 3*nb_sub), sharex=True)
    axes = np.atleast_2d(axes) # even if x or y is 0, axes is 2-dimensional
    # Loop through subsampling methods, oversampling methods if transpose
    for i_sub in range(L_nb[ordre]):
        # Filter columns based on current subsampling method, oversampling methods if transpose
        i_sub_col = [col for col in df_dh.columns[1:] if col.split('-')[ordre%2] == L_methods[ordre%2][i_sub]]

        # Determine y-axis limits based on filtered data
        y_min = df_dh[i_sub_col][50:-50].min().min()
        y_max = df_dh[i_sub_col][50:-50].max().max()
        
        # Create DataFrame with 'x' and current subsampling columns, oversampling columns if transpose
        sub_df = df_dh[['x'] + i_sub_col]
        
        fig.subplots_adjust(hspace=0.5)

        # Loop through oversampling methods, subsampling methods if transpose
        for j_ov in range(L_nb[(ordre+1)%2]):
            
            x, y = (j_ov, i_sub) if transpose else (i_sub, j_ov)

            # Loop through sampling combinations
            for col in i_sub_col:
                # Check if oversampling method matches the current column, if transpose, check if subsampling method matches the current column
                if col.split('-')[(ordre+1)%2] == L_methods[(ordre+1)%2][j_ov]:
                   
                    axes[x, y].plot(sub_df['x'], sub_df[col], color=curve_color, linewidth=2)
                    axes[x, y].set_title(f'{col}')
                    
                    if color: 
                        # Calculate color based on coefficient and apply to subplot background
                        sampling_name = col.split('-')
                        
                        if transpose:
                            color = cmap(norm(coef_df[sampling_name[ordre%2]][sampling_name[(ordre+1)%2]]))
                        else :
                            color = cmap(norm(coef_df[sampling_name[(ordre+1)%2]][sampling_name[ordre%2]]))
                        axes[x,y].set_facecolor(color)
                else:
                    # Plot data with non-matching oversampling method in gray with reduced opacity
                    axes[x, y].plot(sub_df['x'], sub_df[col], color='gray', alpha=0.5)
                
            # Set x and y limits, and enable grid for the subplot
            axes[x, y].set_xlim(sub_df['x'][50], sub_df['x'][sub_df.shape[0] - 50])
            axes[x, y].set_ylim(y_min, y_max)
            # axes[x, y].set_ylim(-0.02, 0.02)
            axes[x, y].grid()
    
    # fig.suptitle(title,fontweight='bold')
    plt.tight_layout()

    if SAVEFIG:
        plt.savefig(os.path.join(fig_dir, "fig3.png"), dpi=400)
    else:
        plt.show()

        
    

    
    

# if __name__ == "__main__" :
#     pass

#%% Creation of synthetic DEM

surface_coefs = [5.,0.06,-0.01] # = [a,b,c] # wave_3d
# fig_dem='wave_3d'
surface_coefs = [5.,0.06,-0.01] # = [a,b,c] # wave_3d
fig_dem='wave_1d'
# surface_coefs = [50,0.05,0.0] # = [a,b,c] # wave_3d
# fig_dem='corripio_2004'

fact_res = 5
res = 1
resamp_low_res = 'bilinear'

dem_high = generate_synthetic_dem(surface_coefs[0],surface_coefs[1],surface_coefs[2],
                             fig_dem, display=True,ampli_bruit=None,res=res)    
# dem_high.save('../results/synth_DEMs/DEM_high.tif')

dem_low_resamp1 = generate_synthetic_dem(surface_coefs[0],surface_coefs[1],surface_coefs[2],
                             fig_dem, display=True,ampli_bruit=None,res=res*fact_res, shift_half_pixel=True)
# dem_low.save('../results/synth_DEMs/DEM_low.tif')

# dem_low_resamp  = dem_high.reproject(ref = dem_low, resampling='average')

dem_low_resamp2  = dem_high.reproject(res = res*fact_res, resampling=resamp_low_res)
# dem_low_resamp.save('../results/synth_DEMs/DEM_low_resamp.tif')

    
#%% Correction of the DEM difference
    
dem_low_corr, terrain_attribute_df, params,df_nmad = cr_dem.correction_terrain_attribute_interv(dem_high, 
                                dem_low_resamp1,
                                resampling_method='bilinear',
                                display_2dbinning=False,
                                display_dhanalyse = True,
                                display_dhmap     = True,
                                terrain_attribute_method ='topographic_position_index',
                                tpi_size  = int(2*fact_res)+1,
                                strategy = 'upscaling',
                                print_statistics = False,
                                fig_dir=fig_dir)
   
# #%% Evaluate different resampling methods
# strategies = ['downscaling', 'upscaling']
# resampling_methods = ['nearest','bilinear','average','lanczos','cubic','cubic_spline']

# df_opti_resamp = pd.DataFrame(columns=resampling_methods, index = strategies) #recording pre-correction statistics
# df_opti_after = pd.DataFrame(columns=resampling_methods, index = strategies) #recording post-correction statistics


# for strategy in strategies:
#     for resamp in resampling_methods:
#         dem_low_corr, terrain_attribute_df, params,df_nmad = cr_dem.correction_terrain_attribute_interv(dem_high, 
#                                         dem_low_resamp, 
#                                         resampling_method=resamp, 
#                                         display_2dbinning=False,
#                                         display_dhanalyse = False,
#                                         display_dhmap     = False,
#                                         terrain_attribute_method ='topographic_position_index',
#                                         tpi_size  = int(2*fact_res)+1,
#                                         strategy = strategy,
#                                         print_statistics = False)
#         df_opti_resamp.loc[strategy, resamp] = float(df_nmad['nmad_bef'])
#         df_opti_after.loc[strategy, resamp] = float(df_nmad['nmad_aft'])

# df_opti_resamp.to_csv('../results/optimal_sampling/'+'DEM_synth_NMAD_bef_'+fig_dem+'_'+str(fact_res)+'_resamp_low_res_'+resamp_low_res+'.csv')
# df_opti_after.to_csv('../results/optimal_sampling/'+'DEM_synth_NMAD_aft_'+fig_dem+'_'+str(fact_res)+'_resamp_low_res_'+resamp_low_res+'.csv')
# # #%% Example of a correction with tpi_gauss (tpi_smooth.py)   
# # dem_low_corr, terrain_attribute_df, params, df_nmad  = cr_dem.correction_terrain_attribute_interv(dem_ref, 
# #                                     dem_low, 
# #                                     resampling_method='cubic', 
# #                                     terrain_attribute_method ='tpi_gauss', 
# #                                     title='TPI large', 
# #                                     tpi_size = 5,
# #                                     tpi_sigma = 5,
# #                                     print_statistics = False, 
# #                                     display_2dbinning=False,
# #                                     display_dhanalyse=True,
# #                                     display_dhmap=True)
    
# # #%% Sampling comparisons, colour comparison table

# #     subsampling_methods  = ['bilinear','average','cubic','nearest','native']  # --> downsampling
# #     oversampling_methods = ['cubic','bilinear','lanczos','cubic_spline']      # --> upsampling
# #     terrain_attribute_methods = ["before","topographic_position_index", "curvature","maximum_curvature",'tpi_gauss']
    
# #     df_dh, df_coef = compare_2parameters(dem,
# #                             oversampling_methods,
# #                             subsampling_methods,
# #                             terrain_attribute_methods,
# #                             'oversampling',
# #                             following_a_cut=False,
# #                             gaussian_filter=True,
# #                             display=True,
# #                             colorized=False,
# #                             transpose=False,
# #                             res_factor=3,
# #                             tpi_size=7,
# #                             dem_low_native = dem_low_native,
# #                             title='Wave 1D')


# #     # Note : 
# #     #     To use the compare_2parameters function, choose a fixed method from 
# #     #     [oversampling, subsampling, terrain_attribute]. The first element of 
# #     #     the fixed method list will be used for correction.

# #     #     The results are stored in df_dh, so if you want to plot the 2D 
# #     #     cross-sections of the DEM, you can call graph_compare_resampling. 
# #     #     The following cell allows you to adjust the display parameters: 
# #     #     whether or not to color the grid, and whether to overlay the 
# #     #     curves by row or by column.

# #     #     graph_compare_resampling is only executed if following_a_cut is set 
# #     #     to True.

    
# # #%% To avoid recalculating the previous cell
# #     coef_corr(df_dh,display=True,xlabel='subsampling', ylabel='Methode 1', methode_fix='??')
# #     graph_compare_resampling(df_dh, color=False, transpose=True, title=f'Wave 1D - Oversampling fixed as {oversampling_methods[0]}')
   
# # #%%# compare_2parameters also works for satellite DEMs - SRTM -
# #     import rasterio.crs
# #     import geoutils as gu
    
# #     SRTM_path = '../data/SRTM_grenoble/N45E005.hgt'    #SRTM  
# #     dem       = xdem.DEM(SRTM_path).astype(np.float32)
# #     dem       = dem.reproject(res=30, crs=rasterio.crs.CRS.from_epsg(32631)) 
    
# #     # Load ROI and crop DEM
# #     roi_SRTM_path = '../data/SRTM_grenoble/ROI_Grenoble_medium.gpkg' # --> EPSG 32631
# #     ROI_SRTM = gu.Vector(roi_SRTM_path).reproject(crs=dem.crs)
# #     dem.crop(ROI_SRTM, inplace=True)
    
    
# #     subsampling_methods  = ['bilinear','average','cubic','nearest']      # --> downsampling
# #     oversampling_methods = ['cubic','bilinear','cubic_spline']           # --> upsampling
# #     terrain_attribute_methods = ["before","topographic_position_index",'curvature']
    
# #     df_dh, df_coef = compare_2parameters(dem,
# #                             oversampling_methods,
# #                             subsampling_methods,
# #                             terrain_attribute_methods,
# #                             'oversampling',
# #                             following_a_cut=True,
# #                             gaussian_filter=False,
# #                             display=True,
# #                             colorized=False,
# #                             transpose=False,
# #                             res_factor=2,
# #                             tpi_size=5,
# #                             dem_low_native = dem_low_native,
# #                             title='Wave 2D')
   
   