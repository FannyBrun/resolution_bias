#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on August 2024

@author: Arnaud Breillad

This code produces two graphs: - NMAD as a function of TPI size
                               - optimal tpi_size as a function of resolution factor

Figures 2.13 in the Rapport_de_stage.pdf
"""

import xdem
import CorrectionMNEv5 as cr_dem
import AnalyseMNE_synth as synth
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress

import matplotlib.ticker as ticker

if __name__ == "__main__" :
    
    pass

#%% Creation of synthetic DEM
    surface_coefs = [15,0.06,-0.01] # = [a,b,c] # wave
    # surface_coefs = [5,-5,2] # = [a,b,c] # polynome
    fig_dem='wave_3d'
    dem_ref = synth.generate_synthetic_dem(surface_coefs[0],surface_coefs[1],surface_coefs[2],
                                 fig_dem, display=True,ampli_bruit=0.2,res=2)
    
    title = f'{fig_dem}'
    
    
   #%% NMAD = f(tpi_size) 
    """
    Plot the evolution of NMAD (normalized median absolute deviation) as a function of TPI size
    for different resolution factors (k). TPI size 0 represents before correction, and 1 represents 
    curvature correction.
    """
    
    fig, ax = plt.subplots()
    # Loop over different resolution factors (k) to assess the effect on NMAD
    for k in [2,4,8]:
        res = dem_ref.res[0]*k 
        print ('\n',10*'-',f'{res}',10*'-')
        # !!!!! parameter resampling has a huge impacton the plot
        dem_low  = dem_ref.reproject(res = res, resampling='bilinear' ) # creation of DEM_low
        dem_er = dem_low.reproject(ref = dem_ref, resampling ='cubic_spline') # creation of DEM_er
        
        dh_before = dem_ref - dem_er
        
        # Mask edges of the DEM to avoid border effects
        edge_size=5
        dh_before.data.mask[0:edge_size, : ]    = True
        dh_before.data.mask[-edge_size:, : ]    = True
        dh_before.data.mask[ : , 0:edge_size]   = True
        dh_before.data.mask[ : , -edge_size:]   = True
        
        
        dh_before_data = dh_before.data.compressed()
        # Filter the data to remove extreme values (outliers)
        dh_before_data_filtered = dh_before_data[(dh_before_data >= np.quantile(dh_before_data,0.025)) & (dh_before_data <= np.quantile(dh_before_data,0.975))]
    
        print (f"Before: {np.mean(dh_before_data_filtered):,.4f} +/- {np.std(dh_before_data_filtered):,.4f} -- NMAD {xdem.spatialstats.nmad(dh_before.data):.4f} m\n")
      
        L_tpi_nmad=[]
        # Add dh_before correction statistics in L_tpi_nmad
        L_tpi_nmad.append([0,np.mean(dh_before_data_filtered),np.std(dh_before_data_filtered),xdem.spatialstats.nmad(dh_before.data)])
        
        dem_low_corr, terrain_attribute_df, params, df_nmad  = cr_dem.correction_terrain_attribute_interv(dem_ref, 
                                            dem_low, 
                                            resampling_method='cubic_spline', 
                                            terrain_attribute_method ='curvature', 
                                            print_statistics = False, 
                                            display_2dbinning=False,
                                            display_dhanalyse=False,
                                            display_dhmap=False)
        
        dh_after = dem_ref - dem_low_corr
        
        dh_after_data  = dh_after.data.compressed()
        dh_after_quant1  = np.quantile(dh_after_data,0.025)
        dh_after_quant2  = np.quantile(dh_after_data,0.975)
        dh_after_data_filtered = dh_after_data[(dh_after_data >= dh_after_quant1) & (dh_after_data <= dh_after_quant2)]
    
        print(f"After curv :  {np.mean(dh_after_data_filtered):,.4f} +/- {np.std(dh_after_data_filtered):,.4f} -- NMAD {xdem.spatialstats.nmad(dh_after.data):.4f} m")
        # Add dh_after curvature correction statistics in L_tpi_nmad
        L_tpi_nmad.append([1,np.mean(dh_after_data_filtered),np.std(dh_after_data_filtered),xdem.spatialstats.nmad(dh_after.data)])
        
        # Loop over different tpi_sizes
        if k <7:
            L_tpi=np.arange (3,12,2)
        else :
            L_tpi=np.arange (3,27,2) #a large k factor implies a minimum reached for large tpi_size
        
        for tpi in L_tpi:            
            dem_low_corr, terrain_attribute_df, params , df_nmad = cr_dem.correction_terrain_attribute_interv(dem_ref, 
                                                dem_low, 
                                                resampling_method='cubic_spline', 
                                                terrain_attribute_method ='topographic_position_index', 
                                                title='TPI large', 
                                                tpi_size = tpi,
                                                print_statistics = False, 
                                                display_2dbinning=False,
                                                display_dhanalyse=False,
                                                display_dhmap=False)
            
            dh_after = dem_ref - dem_low_corr
            
            dh_after_data  = dh_after.data.compressed()
            dh_after_quant1  = np.quantile(dh_after_data,0.025)
            dh_after_quant2  = np.quantile(dh_after_data,0.975)
            dh_after_data_filtered = dh_after_data[(dh_after_data >= dh_after_quant1) & (dh_after_data <= dh_after_quant2)]
        
            print(f"After TPI{tpi} :  {np.mean(dh_after_data_filtered):,.4f} +/- {np.std(dh_after_data_filtered):,.4f} -- NMAD {xdem.spatialstats.nmad(dh_after.data):.4f} m")
            # Add dh_after TPI correction with tpi as tpi_size in statistics in L_tpi_nmad
            L_tpi_nmad.append([tpi,np.mean(dh_after_data_filtered),np.std(dh_after_data_filtered),xdem.spatialstats.nmad(dh_after.data)])
        L_tpi_nmad=np.array(L_tpi_nmad)
        
        # Plot NMAD as a function of TPI size for each resolution factor
        ax.scatter(L_tpi_nmad[:,0], L_tpi_nmad[:,3], marker='o',label=f'facteur res *{k}')
    
    # customize plot appearance
    ax.xaxis.set_major_locator(ticker.MultipleLocator(2))
    ax.set_xlabel('TPI Size', fontweight='bold',fontsize='14')
    ax.set_ylabel('NMAD (en m)',fontsize='14')
    ax.grid(True)  
    
    ax.set_title(f'NMAD evolution on {fig_dem}')
    ax.legend(edgecolor='black',fontsize='14')
    ax = plt.gca()  # Récupérer les axes actuels
    ax.spines['bottom'].set_color('black')  # Axe X
    ax.spines['left'].set_color('black')    # Axe Y
    ax.spines['bottom'].set_linewidth(1.5)    # Épaisseur de l'axe X
    ax.spines['left'].set_linewidth(1.5)
    plt.show()


#%% tpi_size_opti = f(k) , k=resampling factor
    """
    Plot the evolution of the optimal tpi_size (tpi_size with the smallest NMAD)
    as a function of resampling factor (k).
    The optimum tpi_size is determined by making several corrections until a 
    minimum is found. To check that it is indeed a minimum, we look for tpi_size_opti 
    such that NMAD(tpi_size_opti-2) and NMAD(tpi_size_opti+2)>NMAD(tpi_size_opti).
    To save time, not all tpi_size will be tested. It has been observed that the 
    larger k, the larger tpi_size_opti.    
    """
    
    tpi=1  # Initialize TPI size
    # List of resampling factors to test
    # L_k = [2 ** i for i in range(1,6)]
    L_k = list(range(2, 8))+list(range(8, 18,3))
    # L_k = [x for i in range(1, 5) for x in (2 ** i, (2 ** i) + 1)]
    L_max=[] # To store the optimal tpi_size for each resampling factor
    for k in L_k:          
        L_nmad_results=[]  # To store NMAD values for different TPI sizes
        res = dem_ref.res[0]*k
        print (10*'-',f'{res}',10*'-')
        sub='average' #!!!!! Parameter with huge influence
        dem_low  = dem_ref.reproject(res = res, resampling=sub ) # Resample the DEM at a lower resolution
        
        counter = 0 # Counter to track the number of iterations
        # Iterate over tpi_size until the minimum NMAD is found
        # Continue until the penultimate correction is better or almost equal to the last one
        while counter<2 or 0.0001 < L_nmad_results[-2][3]-L_nmad_results[-1][3]:
            counter=counter+1
            tpi=tpi+2 # test the next odd number
            
            dem_low_corr, terrain_attribute_df, params, df_nmad  = cr_dem.correction_terrain_attribute_interv(dem_ref, 
                                                dem_low, 
                                                resampling_method='cubic_spline', 
                                                terrain_attribute_method ='topographic_position_index', 
                                                title='TPI large', 
                                                tpi_size = tpi,
                                                print_statistics = False, 
                                                display_2dbinning=False,
                                                display_dhanalyse=False,
                                                display_dhmap=False)
            
            dh_after = dem_ref - dem_low_corr
            
            # Filter the data to remove extreme values (outliers)
            dh_after_data  = dh_after.data.compressed()
            dh_after_quant1  = np.quantile(dh_after_data,0.025)
            dh_after_quant2  = np.quantile(dh_after_data,0.975)
            dh_after_data_filtered = dh_after_data[(dh_after_data >= dh_after_quant1) & (dh_after_data <= dh_after_quant2)]
        
            print(f"After TPI{tpi} :  {np.mean(dh_after_data_filtered):,.4f} +/- {np.std(dh_after_data_filtered):,.4f} -- NMAD {xdem.spatialstats.nmad(dh_after.data):.4f} m")
            
            L_nmad_results.append([tpi,np.mean(dh_after_data_filtered),np.std(dh_after_data_filtered),xdem.spatialstats.nmad(dh_after.data)])
        # If only two iterations, go back and check lower tpi_size values
        if counter ==2:
            tpi_save=tpi # Save the current tpi size
            tpi=tpi-4 # explore smaller tpi_size values than the penultimate correction
            while tpi >= 3 and (
       counter < 3 or # we need at least 3 tests to check that this is a minimum if tpi>=3
       #search the first minimum before the stabilization of NMAD
      (counter == 3 and -0.0001 < L_nmad_results[0][3] - L_nmad_results[-1][3]) or #if the last correction is better than the first
      (counter > 3 and -0.0001 < L_nmad_results[-2][3] - L_nmad_results[-1][3])): #while the last correction is better than the penultimate
                
                counter=counter+1
                # Reapply TPI correction for smaller tpi_size
                dem_low_corr, terrain_attribute_df, params  = cr_dem.correction_terrain_attribute_interv(dem_ref, 
                                                    dem_low, 
                                                    resampling_method='cubic_spline', 
                                                    terrain_attribute_method ='topographic_position_index', 
                                                    title='TPI large', 
                                                    tpi_size = tpi,
                                                    print_statistics = False, 
                                                    display_2dbinning=False,
                                                    display_dhanalyse=False,
                                                    display_dhmap=False)
                
                dh_after = dem_ref - dem_low_corr
                
                dh_after_data  = dh_after.data.compressed()
                dh_after_quant1  = np.quantile(dh_after_data,0.025)
                dh_after_quant2  = np.quantile(dh_after_data,0.975)
                dh_after_data_filtered = dh_after_data[(dh_after_data >= dh_after_quant1) & (dh_after_data <= dh_after_quant2)]
            
                print(f"After TPI{tpi} :  {np.mean(dh_after_data_filtered):,.4f} +/- {np.std(dh_after_data_filtered):,.4f} -- NMAD {xdem.spatialstats.nmad(dh_after.data):.4f} m")
                
                L_nmad_results.append([tpi,np.mean(dh_after_data_filtered),np.std(dh_after_data_filtered),xdem.spatialstats.nmad(dh_after.data)])
                tpi=tpi-2 # Decrease tpi_size by 2 to test the previous odd number
            tpi=tpi_save  # Restore the saved tpi_size
        tpi=max(tpi-4,3)  # Ensure tpi_size stays within a valid range
        
        L_nmad_results=np.array(L_nmad_results)
        L_max.append([k,L_nmad_results[np.argmin(L_nmad_results[:, 3]),0]])  
        print (f'tpi_size detected: {L_nmad_results[np.argmin(L_nmad_results[:, 3]),0]}')
    
    # Plot the relationship between resampling factor and optimal tpi_size
    L_max=np.array(L_max)
    a,b, r_value, p_value, std_err = linregress(L_max[:,0], L_max[:,1])

    plt.figure(figsize=(8, 6))
    plt.scatter(L_max[:,0], L_max[:,1], color='blue', label='Données')

    x_fit = np.linspace(min(L_max[:,0]), max(L_max[:,0]), 100)
    y_fit = a * x_fit + b
    
    plt.plot(x_fit, y_fit, color='red', label='Ligne de régression')
    
    plt.xlabel('Resolution factor', fontweight='bold',fontsize='14')
    plt.ylabel('TPI Size', fontweight='bold',fontsize='14')
    # plt.title(f'{title} - subsampling={sub} - a={a:,.2f}')
    plt.grid(True)
    plt.yticks(range(0, 40, 5))
    ax = plt.gca() 
    ax.spines['bottom'].set_color('black')  # X-axis
    ax.spines['left'].set_color('black')    # Y-axis
    ax.spines['bottom'].set_linewidth(1.5)  # X-axis line thickness
    ax.spines['left'].set_linewidth(1.5)
    plt.show()

    
    
    