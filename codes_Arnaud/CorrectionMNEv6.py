#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on September 2024

@author: Arnaud Breillad

This code is the most advanced version of the resolution bias correction that I 
developed during a Master’s project. To use it, you need to call the function
correction_terrain_attribute_interv. To save computation time, it is recommended 
to not display the figures by setting the 'display' parameters of the function 
to False. This version includes a special implementation for using my custom 
terrain attribute: tpi_gauss, a feature that hasn't been extensively tested.

The 'main' contains various examples of correcting a DEM with degraded resolution 
compared to its original.

Figures 1.1 ; 1.2 ; 1.3 ; ... in the Rapport_de_stage.pdf
"""

# =============================================================================
# # -- USEFUL LINKS -- #
# =============================================================================
# https://github.com/GlacioHack/geoutils/releases/tag/v0.1.0
# https://xdem.readthedocs.io/en/stable/index.html
# https://geoutils.readthedocs.io/en/stable/index.html

# =============================================================================
# # -- IMPORTS -- #
# =============================================================================
import matplotlib.pyplot as plt
# import tpi_smooth as ext
import xdem
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import inspect # print_return_fct 
import geoutils as gu

# Disable image interpolation: display images without smoothing, preserving the original pixel values.
plt.rcParams["image.interpolation"] = "none" 
# =============================================================================
# # -- FUNCTIONS -- #
# =============================================================================

def model_func(x,a,b):
    """
    Possibly non-linear function to be adjusted

    Parameters
    ----------
    x : TYPE
        DESCRIPTION.
    *params : floats
        a,b,... are parameters of the model

    Returns
    -------
    float
        Result of the model_func(x) with parameters *params

    """
    return a*x+b



def print_return_fct(func):
    """
    Retrieves and returns the expression following the 'return' statement from the source code of a given function.
    
    Parameters
    ----------
    func : function
        The function whose source code is to be inspected.
    
    Returns
    -------
    str
        The expression following the 'return' statement in the given function's source code. 
    
    """
    
    source_lines = inspect.getsourcelines(func)[0] # Obtain the source code of the function
            
    # Search for the line with 'return'
    for line in source_lines:
        line = line.strip()
        if line.startswith('return'):
            return line[len('return '):] # Return the expression after 'return'
        



def correction_terrain_attribute_interv(dem_high, 
                                        dem_low, 
                                        resampling_method='cubic', 
                                        terrain_attribute_method ='topographic_position_index', 
                                        title='', 
                                        tpi_size  = 5,
                                        tpi_sigma = 1,
                                        nb_bin    = 31,
                                        strategy = 'upscaling',
                                        save      = False,
                                        savepath  = '',
                                        print_statistics  = True, 
                                        display_2dbinning = True,
                                        display_dhanalyse = True,
                                        display_dhmap     = True,
                                        fig_dir = None):
    """
    This function calculates the terrain attribute specified by `terrain_attribute_method` for both a reference DEM 
    and a lower-resolution DEM. It analyzes the relationship between this attribute and the 
    difference in elevation between the two DEMs (dh). It also fits model_func to this relationship.

    Parameters
    ----------
    dem_high : xdem.DEM
        The reference Digital Elevation Model (DEM).
    dem_low : xdem.DEM
        The lower-resolution DEM to be compared against the reference DEM.
    resampling_method : str, optional
        The method used to resample the lower-resolution DEM. The default is 'cubic'.
    terrain_attribute_method : str, optional
        The terrain attribute to be analyzed. The default is 'topographic_position_index'.
    title : str, optional
        The title for the plots. If title is None, no title will be displayed. The default is an empty string.
    tpi_size : int, optional 
        The window size for windowed topographic_position_index and tpi_gauss. It must be odd. The default is 5.
    tpi_sigma : float, optional
        The standard deviation of the Gaussian kernel for the tpi_gauss method. The default is 1.
    nb_bin : int, optional
        The number of bins used for the analysis and the fitting model dh=f(terrain_attribute_method). The default is 31.
    save : bool, optional
        If True, saves the dem_low corrected (dem_corr) and the dh after correction (dh_after)
        to the specified `savepath`. The default is False.
    savepath : str, optional
        The path where the dem_low and dh_after will be saved if `save` is True. The default is an empty string.
    print_statistics : bool, optional
        If True, prints statistics related to the correction results. The default is True.
    display_2dbinning : bool, optional
        If True, plot median of dh count along height and terrain_attribute_method. It is the plot of xdem,
        plot_2d_binning. The default is True.
    display_dhanalyse : bool, optional
        If True, displays plots analyzing the difference in elevation (dh) before and after correction in relation to height,
        slope and terrain_attribute_method. The default is True.
    display_dhmap : bool, optional
        If True, displays maps showing the terrain attribute, dh before correction, and dh after correction. The default is True.


    Returns
    -------
    dem_corr : xdem.DEM
        The lower-resolution DEM after resampling and corrected of terrain attribute with the reference DEM.
    terrain_attribute_df : pandas.core.frame.DataFrame
        Dataframe of xdem.spatialstats.nd_binning, statistics  of terrain attribute in dem_high.
    params : Array of float
        parameter of model_func wich fit the curve dh: f(terrain_attribute)
    df_nmad : DataFrame
        values of nmad of dh before correction, after correction and efficiency coefficient of the correction
    """   

    res_low   = dem_low.res[0]
    res_high = dem_high.res[0]
    
    if strategy == 'downscaling':
        dem_resamp = dem_low.reproject(ref = dem_high, resampling = resampling_method)  # projection of the high-resolution DEM on the reference DEM
        dem_ref = dem_high.copy()
        dem_ref.data.mask = dem_high.data.mask # Copy of original mask

    else:
        dem_resamp = dem_high.reproject(ref = dem_low, resampling = resampling_method)  # projection of the low-resolution DEM on the reference DEM
        dem_ref = dem_low.copy()
        dem_ref.data.mask = dem_low.data.mask # Copy of original mask

    dem_resamp.data.mask = dem_resamp.data.mask | dem_ref.data.mask
    dem_ref.data.mask = dem_resamp.data.mask | dem_ref.data.mask

    if terrain_attribute_method == 'topographic_position_index' or terrain_attribute_method == 'tpi_gauss':
        edge_size = tpi_size
    else :
        edge_size = int(res_low+1)
        
    # edge_size = 20 # I didn't really understand the edge effects, adding this line to be wide
    # edge removal for correction
    dem_resamp.data.mask[0:edge_size, : ]    = True
    dem_resamp.data.mask[-edge_size:, : ]    = True
    dem_resamp.data.mask[ : , 0:edge_size]   = True
    dem_resamp.data.mask[ : , -edge_size:]   = True

    if strategy == 'downscaling':
        dh_before = dem_high - dem_resamp # Calculating dh before correction
    else:
        dh_before = dem_low - dem_resamp # Calculating dh before correction

    # -- Calculating terrain attributes from high resolution DEM -- #
    slope_ref = xdem.terrain.slope(dem_high)
    terrain_attribute  = xdem.terrain.get_terrain_attribute(dem_high, attribute=terrain_attribute_method,window_size=tpi_size) 
    
    if strategy == 'upscaling':
        slope_ref = slope_ref.reproject(ref = dem_low, resampling = resampling_method)
        terrain_attribute = terrain_attribute.reproject(ref = dem_low, resampling = resampling_method)

    valid_mask = ~slope_ref.data.mask  & ~dh_before.data.mask & ~terrain_attribute.data.mask
    
    
    # -- Text of terrain_attribute'statistics -- #
    txt_stat_terrain_attribute  = f"shape MNT : {dem_ref.data.shape}\n"
    txt_stat_terrain_attribute += f"size  MNT : {dem_ref.data.size:,.0f}\n"
    txt_stat_terrain_attribute += f"nb 0      : {np.sum(terrain_attribute.data.data == 0.0):,.0f}\n"
    txt_stat_terrain_attribute += f"nb Nan    : {np.sum(np.isnan(terrain_attribute.data.data)):,.0f}\n"
    txt_stat_terrain_attribute += f"nb dh >50 : {np.sum(np.abs(dh_before.data.compressed()) > 50):,.0f}\n"
   
    if terrain_attribute_method == 'topographic_position_index':
        terrain_attribute_method = f'TPI_{tpi_size}'
   
    if print_statistics :
        print('\n','\033[1;33m#\033[0m'*50)
        print('\033[1;33m-\033[0m'*10,f'   {title} - {terrain_attribute_method}   ','\033[1;33m-\033[0m'*10)
        print(f"res dem_high = {res_high}")
        print(f"res dem_low  = {res_low}")
        print ('\nInvalid data statistics for curvature')
        print("\033[1;33m"+txt_stat_terrain_attribute+"\033[0m")
    # --------------------------- #

    # -- Values -- #
    dem_ref_values = np.unique(np.nanquantile(dem_ref.data.compressed(), np.linspace(0.025, 0.975, nb_bin)))[1:-1]
    slopes_values  = np.unique(np.nanquantile(slope_ref.data.compressed(), np.linspace(0.025, 0.975, nb_bin)))[1:-1]
    terrain_attribute_values = np.unique(np.nanquantile(terrain_attribute.data.compressed(), np.linspace(0.025, 0.975, nb_bin)))[1:-1]

    curv_min   = np.quantile(terrain_attribute.data.compressed(),0.025) # minimum terrain_attribute of the modelisation interval  
    curv_max   = np.quantile(terrain_attribute.data.compressed(),0.975) # maximum terrain_attribute of the modelisation interval
    # ----------------------- #

    # -- err_distrib(terrain_attribute) and model estimation (axs[2]) -- #
    df = xdem.spatialstats.nd_binning(
        values=dh_before.data[valid_mask].compressed(),
        list_var=[dem_ref.data[valid_mask].compressed(),terrain_attribute.data[valid_mask].compressed()],
        list_var_names=["height_ref", "terrain_attribute"],
        statistics=["count", xdem.spatialstats.nmad,np.nanmedian, np.nanmean],
        list_var_bins=[dem_ref_values,  terrain_attribute_values],
    )



    terrain_attribute_df = df[(df['nd'] == 1) & (df['terrain_attribute'].notna())& (df['count']!=0)].copy()    
    # add a column that is the middle of the terrain_attribute interval
    terrain_attribute_df['mid'] = terrain_attribute_df['terrain_attribute'].apply(lambda x: x.mid)
    
    # Find the element index closest to the quantile for a more robust model calculation (curv fit at 95%)
    ind_model_min = (np.abs(terrain_attribute_df['mid'] - curv_min)).argmin()
    ind_model_max = (np.abs(terrain_attribute_df['mid'] - curv_max)).argmin()
    
    # curve_fit with model_func 
    params, params_cov = curve_fit(model_func,terrain_attribute_df['mid'][ind_model_min:ind_model_max+1],
                                               terrain_attribute_df['nanmedian'][ind_model_min:ind_model_max+1])
    
    terrain_attribute_df['dh_modele'] = model_func(terrain_attribute_df['mid'], *params) # calculates dh with the model and estimated parameters
    # ------------------------------------------------------ # 
    
    # -- Text of model's statistics -- # 
    if print_statistics :
        txt_model=f"Model parameters :\n{print_return_fct(model_func)}"
        txt_model_stats =""
        for i in range (len(params)):
            letter = chr(97 + i)   # Convert i to a letter ('a' for 0, 'b' for 1, etc.)
            # print name of parameter, its value and its standard deviation
            txt_model_stats += "{} = {:.4f}".format(letter, params[i]) + ' +/- ' + "{:.1g}".format(params_cov[i][i]) + '\n'

        print (txt_model)
        print("\033[1;33m" + txt_model_stats+ "\033[0m")
    # -------------------------------- #
    
    # -- Error correction -- #
    err = terrain_attribute.copy(new_array = model_func(terrain_attribute.data.data, *params))
    err.data.mask = terrain_attribute.data.mask # Copy of original mask
    # err.data.mask = dh_before.data.mask # Copy of original mask

    # Creation of a corrected DEM compensating for the calculated error
    dem_corr = dem_resamp.copy(new_array = dem_resamp.data.data + err.data.data) 
    dem_corr.data.mask = err.data.mask | dem_resamp.data.mask # Copy of original mask

    if strategy == 'downscaling':
        dh_after = dem_high - dem_corr # Calculating dh before correction
    else:
        dh_after = dem_low - dem_corr # Calculating dh before correction
    del err, dem_resamp
    # dh_after.data.mask = dh_before.data.mask
    # ---------------------- #
    
    # -- Save DEM -- #
    if save:
        dem_corr.save(f'{savepath}_corr.tif')
        dh_after.save(f'{savepath}_dhafter.tif')
    # -------------- #
    

    # -- print stats -- #
    nmad_bef = gu.stats.nmad(dh_before.data)
    nmad_aft = gu.stats.nmad(dh_after.data)
    r = (nmad_bef- nmad_aft)/nmad_bef # efficiency coefficient
    df_nmad = pd.DataFrame([[nmad_bef,nmad_aft,r]], columns=['nmad_bef','nmad_aft','r']) #recording correction statistics
    
    txt_nmad_bef=f'NMAD={nmad_bef*100:.1f} cm'
    txt_nmad_aft=f'NMAD={nmad_aft*100:.1f} cm'
    
    if print_statistics :
        
        dh_before_data   = dh_before.data.compressed()
        dh_before_quant1 = np.quantile(dh_before_data,0.025)
        dh_before_quant2 = np.quantile(dh_before_data,0.975)
        dh_before_data   = dh_before_data[(dh_before_data >= dh_before_quant1) & (dh_before_data <= dh_before_quant2)]

        dh_after_data   = dh_after.data.compressed()
        dh_after_quant1 = np.quantile(dh_after_data,0.025)
        dh_after_quant2 = np.quantile(dh_after_data,0.975)
        dh_after_data   = dh_after_data[(dh_after_data >= dh_after_quant1) & (dh_after_data <= dh_after_quant2)]

        txt_columns_name = "dh mean 0.95 +/- std 0.95 -- NMAD" # mean and std of the 95% of the central values of dh
        txt_dh_stats =f"Before: {np.mean(dh_before_data):,.4f} +/- {np.std(dh_before_data):,.4f} -- NMAD {gu.stats.nmad(dh_before.data):.4f} m\n"
        txt_dh_stats+=f"After:  {np.mean(dh_after_data):,.4f} +/- {np.std(dh_after_data):,.4f} -- NMAD {gu.stats.nmad(dh_after.data):.4f} m\n"
        txt_dh_stats+=f"r = (NMAD_bef-NMAD_aft)/NMAD_bef = {r*100:,.1f}%\n"
        
        del dh_before_data, dh_after_data
      
        print("Statistics : " + txt_columns_name)
        print ("\033[1;33m" + txt_dh_stats + "\033[0m" )  
    
    if r <= 0 :
        print (f"!!! wrong correction !!!\n(NMAD_bef-NMAD_aft)/NMAD_bef = {r*100:,.1f}%")
    # ----------------- #
    


    # -- Plot -- #
    
    if display_2dbinning :
        fig0, ax = plt.subplots(figsize=(10, 8))
        
        # keep only 1d stats, where 'terrain_attribute' is not Nan
        nanmedian_values = df[(df['nd'] == 1) & (~df['terrain_attribute'].isna())]['nanmedian']
        
        xdem.spatialstats.plot_2d_binning(
                                            df,
                                            "height_ref",
                                            "terrain_attribute",
                                            "nanmedian",
                                            "Height ref(m)",
                                            f"{terrain_attribute_method}",
                                            "Median of dh (m)",
                                            ax=ax,
                                            cmap= plt.cm.RdYlGn,
                                            nodata_color='black',
                                            vmin=-max(abs(np.max(nanmedian_values)),abs(np.min(nanmedian_values))),
                                            vmax= max(abs(np.max(nanmedian_values)),abs(np.min(nanmedian_values)))
                                       )
        if title is not None:
            ax.set_title(f"{title} (with res_low={round(res_low, 1)}, res_high={res_high} and method = {terrain_attribute_method} - {resampling_method} - {strategy})", 
                  fontweight='bold', fontsize=14, pad=10)
        plt.tight_layout()
        if fig_dir is not None:
            plt.savefig(f"{fig_dir}/fig2.png", dpi=400)
        else:
            plt.show()
        
        
    if display_dhanalyse :
# =============================================================================
#       ANALYSE FIGURE
# =============================================================================
        fig1, axs  = plt.subplots(1, 3, figsize=(20,5))
                          
        # axs[0] -- Altitude distribution of dem_high
        height_df = df[(df['nd'] == 1) & (df['height_ref'].notna())].copy()
        height_df['mid'] = height_df['height_ref'].apply(lambda x: x.mid) 
        
        height_after_df = xdem.spatialstats.nd_binning(
            values=dh_after.data[valid_mask].compressed(),
            list_var=[dem_ref.data[valid_mask].compressed()],
            list_var_names=["height_ref"],
            statistics=["count", xdem.spatialstats.nmad,np.nanmedian],
            list_var_bins=[dem_ref_values],
        ) 
        height_after_df['mid'] = height_after_df['height_ref'].apply(lambda x: x.mid)

        z_min=height_df['mid'].min()
        z_max=height_df['mid'].max()
        y0max = np.nanmax(height_df['nanmedian'] + height_df['nmad']) 
        y0min = np.nanmin(height_df['nanmedian'] - height_df['nmad'])
        scale_y0 = np.nanmean(height_after_df['nmad'])
        
        # axs[0].set_ylim(y0min,y0max)
        axs[0].set_ylim(-scale_y0,scale_y0)
        axs[0].set_ylabel('dh in m',color='C0', fontweight='bold',fontsize='14')
        axs[0].set_xlim(z_min, z_max)
        axs[0].set_xlabel('Height (in m)', fontweight='bold',fontsize='14')
        axs[0].tick_params(axis='y', labelcolor='C0',labelsize=16)
        axs[0].tick_params(axis='x', labelsize=16)
        axs[0].grid()    
        
        # median and NMAD before correction of dh with height intervals of dem_ref
        axs[0].scatter(height_df["mid"],height_df["nanmedian"],label='median dh before',color='C0') 
        axs[0].fill_between(height_df["mid"], height_df["nanmedian"]-height_df["nmad"],
                            height_df["nanmedian"]+height_df["nmad"],alpha=0.4, label='NMAD dh before',color='C0')
        
        # median and NMAD after correction of dh with height intervals of dem_ref
        axs[0].scatter(height_after_df["mid"],height_after_df["nanmedian"],label='median dh after',color='C1',alpha=0.5) 
        axs[0].fill_between(height_after_df["mid"], height_after_df["nanmedian"]-height_after_df["nmad"],
                            height_after_df["nanmedian"]+height_after_df["nmad"],alpha=0.3, label='NMAD dh after',color='C1')
       
        # axs[0]bis -- distribution of height
        height_df_left = np.array([interval.left for interval in height_df['height_ref']]) # to get intervals instead of values
        height_df_left = np.append(height_df_left,height_df['height_ref'].iloc[-1].right)  # len(intervals)=len(values)-1
    
        
        ax0bis = axs[0].twinx()
        ax0bis.set_ylabel('Distribution', color='green', fontweight='bold',fontsize='14')  
        ax0bis.stairs(height_df['count'], height_df_left, fill=False, color='green',label='height intervals of DEM_ref' ,linewidth=2)
        ax0bis.tick_params(axis='y', labelcolor='green',labelsize=16)
        ax0bis.set_ylim(0,np.max(height_df['count'])*1.1)
        
        # legends of axs[0] and axs[0]bis
        handles0, labels0 = ax0bis.get_legend_handles_labels()
        filtered_handles0 = [h for h, l in zip(handles0, labels0) if l == 'height intervals of dem_high']
        filtered_labels0  = ['height intervals of dem_high']          
        axs[0].legend(filtered_handles0, filtered_labels0,fontsize='14',loc='lower left')
        
        # axs[1] -- dh distribution in relation to slope_ref
        slope_df = xdem.spatialstats.nd_binning(
                                                    values=dh_before.data[valid_mask].compressed(),
                                                    list_var=[slope_ref.data[valid_mask].compressed()],
                                                    list_var_names=["slope_ref"],
                                                    statistics=["count", xdem.spatialstats.nmad,np.nanmedian],
                                                    list_var_bins=[slopes_values],
                                                    )
        slope_df['mid'] = slope_df['slope_ref'].apply(lambda x: x.mid)
        
        slope_after_df = xdem.spatialstats.nd_binning(
            values=dh_after.data[valid_mask].compressed(),
            list_var=[slope_ref.data[valid_mask].compressed()],
            list_var_names=["slope_ref"],
            statistics=["count", xdem.spatialstats.nmad,np.nanmedian],
            list_var_bins=[slopes_values],
        ) 
        slope_after_df['mid'] = slope_after_df['slope_ref'].apply(lambda x: x.mid)
        
        slope_min = slope_df['mid'].min()
        slope_max = slope_df['mid'].max()
        y1max = np.nanmax((slope_df[(slope_df['mid' ]<= slope_max )]['nanmedian']) + (slope_df[(slope_df['mid' ]<= slope_max )]['nmad']))
        y1min = np.nanmin((slope_df[(slope_df['mid' ]<= slope_max )]['nanmedian']) - (slope_df[(slope_df['mid' ]<= slope_max )]['nmad']))
        
        axs[1].set_ylim(y1min,y1max)
        axs[1].set_ylabel('dh in m',color='C0', fontweight='bold',fontsize='14')
        axs[1].set_xlabel('Slope in °', fontweight='bold',fontsize='14')
        axs[1].set_xlim(slope_min, slope_max) 
        axs[1].tick_params(axis='y', labelcolor='C0', labelsize=16)
        axs[1].tick_params(axis='x',  labelsize=16)
        axs[1].grid()  
        
        # median and NMAD before correction of dh with slope intervals of dem_high         
        axs[1].scatter(slope_df['mid'],slope_df['nanmedian'],label='median before',color='C0')  
        axs[1].fill_between(slope_df["mid"], slope_df["nanmedian"]-slope_df["nmad"],
                           slope_df["nanmedian"]+slope_df["nmad"],alpha=0.4, label='NMAD dh before')
        
        # median and NMAD after correction of dh with slope intervals of dem_high 
        axs[1].scatter(slope_after_df["mid"],slope_after_df["nanmedian"],label='median dh after',color='C1',alpha=0.5) 
        axs[1].fill_between(slope_after_df["mid"], slope_after_df["nanmedian"]-slope_after_df["nmad"],
                            slope_after_df["nanmedian"]+slope_after_df["nmad"],alpha=0.3, label='NMAD dh after',color='C1')

        # axs[1]bis -- distribution of slope_ref
        slope_df_left = np.array([interval.left for interval in slope_df['slope_ref']]) # to get intervals instead of values
        slope_df_left = np.append(slope_df_left,slope_df['slope_ref'].iloc[-1].right)   # len(intervals)=len(values)-1
          
        ax1bis = axs[1].twinx()
        ax1bis.set_ylabel('Distribution', color='green', fontweight='bold',fontsize='14')  
        ax1bis.set_ylim(0,np.max(slope_df['count'])*1.1)
        ax1bis.stairs(slope_df['count'], slope_df_left, fill=False, color='green',label='slope intervals of dem_high',linewidth=2)
        ax1bis.tick_params(axis='y', labelcolor='green', labelsize=16)
        
        # legends of axs[1] and axs[1]bis
        handles1, labels1 = ax1bis.get_legend_handles_labels()
        filtered_handles1 = [h for h, l in zip(handles1, labels1) if l == 'slope intervals of dem_high']
        filtered_labels1 = ['slope intervals of dem_high']          
        axs[1].legend(filtered_handles1, filtered_labels1,fontsize='14',loc='lower left')
        
        # axs[2] -- dh distribution in relation to terrain_attribute        
        terrain_attribute_after_df = xdem.spatialstats.nd_binning(
            values=dh_after.data[valid_mask].compressed(),
            list_var=[terrain_attribute.data[valid_mask].compressed()],
            list_var_names=["terrain_attribute"],
            statistics=["count", xdem.spatialstats.nmad,np.nanmedian],
            list_var_bins=[terrain_attribute_values],
        ) 
        
        terrain_attribute_after_df['mid'] = terrain_attribute_after_df['terrain_attribute'].apply(lambda x: x.mid)
        
        y2max = max(terrain_attribute_df['nanmedian'] + terrain_attribute_df['nmad']) 
        y2min = min(terrain_attribute_df['nanmedian'] - terrain_attribute_df['nmad']) 
        curv_min_x = terrain_attribute_df['mid'].min() 
        curv_max_x = terrain_attribute_df['mid'].max() 

        axs[2].set_ylim(y2min,y2max)
        axs[2].set_ylabel('dh in m',color='C0', fontweight='bold',fontsize='14')
        axs[2].set_xlabel(f'{terrain_attribute_method}', fontweight='bold',fontsize='14')
        axs[2].set_xlim(curv_min_x,curv_max_x)
        axs[2].tick_params(axis='y', labelcolor='C0', labelsize=16)
        axs[2].tick_params(axis='x', labelsize=16)
        axs[2].grid()     

        # median and NMAD after correction of dh with terrain_attribute intervals of dem_high 
        axs[2].scatter(terrain_attribute_df["mid"],terrain_attribute_df["nanmedian"],label='median dh before',color='C0') 
        axs[2].fill_between(terrain_attribute_df["mid"], terrain_attribute_df["nanmedian"]-terrain_attribute_df["nmad"],
                            terrain_attribute_df["nanmedian"]+terrain_attribute_df["nmad"],alpha=0.4, label='NMAD dh before')
        
        # median and NMAD before correction of dh with terrain_attribute intervals of dem_high 
        axs[2].scatter(terrain_attribute_after_df["mid"],terrain_attribute_after_df["nanmedian"],label='median dh after',color='C1',alpha=0.5) 
        axs[2].fill_between(terrain_attribute_after_df["mid"], terrain_attribute_after_df["nanmedian"]-terrain_attribute_after_df["nmad"],
                            terrain_attribute_after_df["nanmedian"]+terrain_attribute_after_df["nmad"],alpha=0.3, label='NMAD dh after',color='C1')
        
        # curv-fit of model
        axs[2].plot(terrain_attribute_df["mid"], terrain_attribute_df['dh_modele'], 'b--',alpha=0.7, label=f'Model dh = f({terrain_attribute_method})')
        
        # axs[2]bis -- distribution of terrain_attribute
        terrain_attribute_df_left = np.array([interval.left for interval in terrain_attribute_df['terrain_attribute']])        # to get intervals instead of values
        terrain_attribute_left = np.append(terrain_attribute_df_left,terrain_attribute_df['terrain_attribute'].iloc[-1].right) # len(intervals)=len(values)-1
          
        ax2bis = axs[2].twinx()
        ax2bis.set_ylabel('Distribution', color='green', fontweight='bold',fontsize='14')  
        ax2bis.stairs(terrain_attribute_df['count'], terrain_attribute_left, fill=False, color='green',label=f'{terrain_attribute_method} intervals of dem_high',linewidth=2)
        ax2bis.tick_params(axis='y', labelcolor='green', labelsize=16)
        ax2bis.set_ylim(0,np.max(terrain_attribute_df['count'])*1.1)

        # legends of axs[2] and axs[2]bis
        label_filter = f'{terrain_attribute_method} intervals of dem_high'
        handles2, labels2 = ax2bis.get_legend_handles_labels()
        filtered_handles2 = [h for h, l in zip(handles2, labels2) if l == label_filter]
        filtered_labels2 = [label_filter]          
        axs[2].legend(filtered_handles2, filtered_labels2,fontsize='14',loc='lower right')
        
        # legend common to all 3 plots
        lines_2a, labels_2a = axs[2].get_legend_handles_labels()
        lines_2b, labels_2b = ax2bis.get_legend_handles_labels()
        lines_2b_filtered = [line for line, label in zip(lines_2b, labels_2b) if label != label_filter]
        labels_2b_filtered = [label for label in labels_2b if label != label_filter]
        lines_2  = lines_2a + lines_2b_filtered
        labels_2 = labels_2a + labels_2b_filtered  
        
        legend=fig1.legend(
                lines_2, labels_2,
                loc='lower center',
                fontsize='14',
                ncol=5,
                bbox_to_anchor=(0.5, 0.85),
                frameon=True,  
                edgecolor='black',
                
                # prop={'weight': 'bold'} # Texte en gras
            )
        legend.get_frame().set_linewidth(1.2)
        
        # black edges of the 3 plots
        for ax in axs:
            ax.spines['top'].set_linewidth(1.5)
            ax.spines['right'].set_linewidth(1.5)
            ax.spines['bottom'].set_linewidth(1.5)
            ax.spines['left'].set_linewidth(1.5)
            
        if title is not None:
            fig1.suptitle(f"{title} (with res_er={round(res_low,3)}, res_ref={dem_high.res[0]} and method = {terrain_attribute_method} - {resampling_method} - {strategy})",fontweight='bold') 
        plt.tight_layout()
        fig1.subplots_adjust(top=0.85, wspace=0.4)
        if fig_dir is not None:
            plt.savefig(f"{fig_dir}/fig3.png", dpi=400)
        else:
            plt.show()

    if display_dhmap :
# =============================================================================
#       Correction FIGURE
# =============================================================================
        fig2, axs  = plt.subplots(1, 3, figsize=(15,5))
        
        # axs[0] -- terrain_attribute_method of dem_high
        terrain_attribute.plot(ax=axs[0], cmap='RdYlGn', vmin=np.quantile(terrain_attribute.data.compressed(),0.01), 
                                vmax=np.quantile(terrain_attribute.data.compressed(),0.99),
                                interpolation = None,
                                title=f'{terrain_attribute_method} of dem_high')
        # terrain_attribute.plot(ax=axs[0], cmap='RdYlGn', vmin=-40,vmax=40, 
                               
        #                         title=f'{terrain_attribute_method} of dem_high')
        # axs[0].set_xticks(np.arange(700000, 701001, 250)) # for synthetic DEMs
        axs[0].tick_params(axis='both', labelsize=14)
        axs[0].set_xticklabels(axs[0].get_xticklabels(), rotation=-15) 
        
        # axs[1] -- dh before correction
        dh_cmap   = max(abs(np.quantile(dh_before.data.compressed(),0.01)),np.quantile(dh_before.data.compressed(),0.99))
        dh_before.plot(ax=axs[1],cmap='bwr',vmin=-dh_cmap,vmax=dh_cmap,interpolation = None,title='dh before correction')
        
        # text box to display NMAD
        axs[1].text(0.987, 0.99, txt_nmad_bef, 
            horizontalalignment='right', verticalalignment='top', 
            transform=axs[1].transAxes, fontsize=16, color='black',
            bbox=dict(facecolor='white', edgecolor='black', linewidth=1.3, boxstyle='round,pad=0.3')) 
        axs[1].tick_params(axis='both', labelsize=14)
        axs[1].set_xticklabels(axs[1].get_xticklabels(), rotation=-15)
        # axs[1].set_xticks(np.arange(700000, 701001, 250)) # for synthetic DEMs
        
        # axs[2] -- dh after correction
        dh_after.plot(ax=axs[2],cmap='bwr',vmin=-dh_cmap,vmax=dh_cmap,interpolation = None, title='dh after correction')

        # text box to display NMAD
        axs[2].text(0.987, 0.99, txt_nmad_aft, 
            horizontalalignment='right', verticalalignment='top', 
            transform=axs[2].transAxes, fontsize=16, color='black',
            bbox=dict(facecolor='white', edgecolor='black', linewidth=1.3, boxstyle='round,pad=0.3'))  
        axs[2].tick_params(axis='both', labelsize=14)
        axs[2].set_xticklabels(axs[2].get_xticklabels(), rotation=-15)
        # axs[2].set_xticks(np.arange(700000, 701001, 250))  # for synthetic DEMs
        
        if title is not None:
            fig2.suptitle(f"{title} (with res_er={round(res_low,1)}, res_ref={dem_high.res[0]} and methods = {terrain_attribute_method} - {resampling_method} - {strategy})",fontweight='bold')
        plt.tight_layout()
        if fig_dir is not None:
            plt.savefig(f"{fig_dir}/fig4.png", dpi=400)
        else:
            plt.show()

    # ---------- #

    return dem_corr, terrain_attribute_df, params, df_nmad



# if __name__ == "__main__" :
#     pass
#     import geoutils as gu
#     import rasterio.crs
#     import AnalyseMNE_synth as syn
    
#     #%% DEM synthetic
#     surface_coefs = [25,1/10,-0.01] # = [a,b,c]
#     dem = syn.generate_synthetic_dem(surface_coefs[0],surface_coefs[1],surface_coefs[2],'wave_1d', display=False,res=10)
    
#     # -- Loading the DEM with a lower resolution -- #
#     res_factor=2
#     res = dem.res[0]*res_factor
#     dem_low  = dem.reproject(res = res, resampling='bilinear' )

#     dem_low_corr, terrain_attribute_df, params, df_nmad = correction_terrain_attribute_interv(dem, dem_low, 
#                                                                                      display_2dbinning=False, 
#                                                                                      title = None
#                                                                                     )
    
#     #%% SRTM_low compared with SRTM
    
#     # -- Loading the reference DEM -- #
#     SRTM_path = '../data/SRTM_grenoble/N45E005.hgt'  
#     dem      = xdem.DEM(SRTM_path).astype(np.float32)
    
#     # Load ROI and crop DEM
#     roi_SRTM_path = '../data/SRTM_grenoble/ROI_Grenoble_medium.gpkg' 
#     ROI_SRTM = gu.Vector(roi_SRTM_path).reproject(crs=dem.crs)
#     dem.crop(ROI_SRTM, inplace=True)
    
#     # Reproject on UTM zone with an integer resolution
#     dem = dem.reproject(crs=rasterio.crs.CRS.from_epsg(32631)) # Warning epsg 32631 for Grenoble
#     dem = dem.reproject(res=round(dem.res[0])) 
#     # ------------------------------- #
    
#     # -- Loading the DEM with a lower resolution -- #
#     res = dem.res[0]*2
#     dem_low  = dem.reproject(res = res, resampling='bilinear' )
        
#     # -- Correction of incorrect DEM -- #
#     dem_corr, terrain_attribute_df, params, df_nmad = correction_terrain_attribute_interv(
#                                         dem, 
#                                         dem_low, 
#                                         resampling_method='cubic_spline', 
#                                         terrain_attribute_method ='topographic_position_index', 
#                                         title='SRTM',  
#                                         print_statistics = True, 
#                                         display_2dbinning=False,
#                                         display_dhanalyse=True,
#                                         display_dhmap=True
#                                         )
    
#     #%% Pleiades_low compared with Pleiades
    
#     # -- Loading the reference DEM -- #
#     Pleiades_path = '../data/Pleiades_argentiere/20120819_DEM_4m.tif'  
#     dem      = xdem.DEM(Pleiades_path).astype(np.float32)
    
#     # Load ROI and crop DEM
#     roi_Pleiades_path = '../data/Pleiades_argentiere/ROI_Argentiere.gpkg' 
#     ROI_Pleiades = gu.Vector(roi_Pleiades_path).reproject(crs=dem.crs)
#     dem.crop(ROI_Pleiades, inplace=True)
    
#     # Reproject on UTM zone with an integer resolution
#     dem = dem.reproject(crs=rasterio.crs.CRS.from_epsg(32632)) 
#     dem = dem.reproject(res=round(dem.res[0])) 
#     # ------------------------------- #
    
#     # -- Loading the DEM with a lower resolution -- #
#     res = dem.res[0]*6
#     dem_low  = dem.reproject(res = res, resampling='bilinear' )
        
#     # -- Correction of incorrect DEM -- #
#     dem_corr, terrain_attribute_df, params, df_nmad = correction_terrain_attribute_interv(
#                                         dem, 
#                                         dem_low, 
#                                         resampling_method='cubic_spline', 
#                                         terrain_attribute_method ='topographic_position_index', 
#                                         title='Pleiades',  
#                                         tpi_size=15,
#                                         print_statistics = True, 
#                                         display_2dbinning=False,
#                                         display_dhanalyse=True,
#                                         display_dhmap=True
#                                         )


