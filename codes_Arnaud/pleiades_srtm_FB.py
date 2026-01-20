#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on June 2024

@author: Arnaud Breillad

Concrete application of resolution bias correction on satellite data from different sensors.

This code is a comparison between the 2017 Pleiades data and the 2001 SRTM. 
The third cell may not be executed. This code should be converted into a function. However, 
by running it cell by cell, you can choose the optimal coregistration and outlier 
definition.

Figures 3.18 in the Rapport_de_stage.pdf
"""
import contextily as ctx
import numpy as np
import xdem
import matplotlib.pyplot as plt
import CorrectionMNEv6 as cr
import geoutils as gu
import rasterio.crs
import pandas as pd



resampling_methods = ['nearest','bilinear','cubic','cubic_spline','lanczos','average',
                      'mode','max','min','med','q1','q3','sum','rms']

terrain_attribute_method = ["terrain_ruggedness_index","roughness",  "rugosity","fractal_roughness" ,
                            "slope", "aspect","hillshade","planform_curvature","profile_curvature",
                            "curvature","maximum_curvature","topographic_position_index"]


# =============================================================================
# Parameters of comparison #     
# =============================================================================
sampling_methode = 'cubic'
tpi_size         = 11  #(for cubic_spline : tpi_size_opti=5 for res = 30m ; tpi_size_opti=33 for res=5m )
res              = 5 # resolution used for dh calculations and correction (5m or 30m)

#%% 1- Loading data

# -- Load ROI -- #
roi_pl_srtm_path = '../data/pleiades_srtm/pleiade_srtm_roi.gpkg' # --> EPSG 32632
ROI_pl_srtm = gu.Vector(roi_pl_srtm_path).reproject(crs=rasterio.crs.CRS.from_epsg(32632))

# -- Load outlines -- #
roi_pl_forest_path = '../data/pleiades_srtm/forest_Mont-Blanc_ESACCI_delainey/forest_Mont-Blanc_ESACCI_delainey.shp' # --> EPSG 32632
forest_outlines = gu.Vector(roi_pl_forest_path).reproject(crs=ROI_pl_srtm.crs)
roi_RGI = '../data/pleiades_srtm/RGI7/RGI2000-v7.0-G-11_central_europe.shp'
glacier_outlines = gu.Vector(roi_RGI).reproject(crs=ROI_pl_srtm.crs)
glacier_outlines.crop(ROI_pl_srtm,inplace=True)

# -- Loading pleiades DEM -- # 
pleiades_path = '../data/pleiades_srtm/Pleiades_Mont-Blanc_2017-10-25_DEM_5m.tif' 
dem_pl = xdem.DEM(pleiades_path).astype(np.float32)

# -- Loading SRTM -- # 
srtm_path = '../data/pleiades_srtm/srtm_nasadem.tif' 
dem_srtm  = xdem.DEM(srtm_path).astype(np.float32)
dem_srtm  = dem_srtm.reproject(crs=ROI_pl_srtm.crs, resampling = 'cubic', res = 30) # Reproject on UTM zone

dem_pl_proj_srtm = dem_pl.reproject(dem_srtm, resampling = sampling_methode) # Reproject on UTM zone with an integer resolution
dem_srtm_proj_pl  = dem_srtm.reproject(dem_pl, resampling = sampling_methode) 


# Rough filter to remove SRTM bad data at high elevation
# DO NOT ACTIVATE in the general case
outliers=dem_pl.data.data>2950
outliers=outliers.astype(bool)
dem_pl.data.mask = dem_pl.data.mask | outliers

outliers_SRTM=dem_srtm.data.data>2950
outliers_SRTM=outliers_SRTM.astype(bool)
dem_srtm.data.mask = dem_srtm.data.mask | outliers_SRTM

inlier_mask_pl = ~forest_outlines.create_mask(dem_pl)
inlier_mask_pl = inlier_mask_pl & ~glacier_outlines.create_mask(dem_pl)
dem_pl.data.mask = dem_pl.data.mask | ~inlier_mask_pl.data.data # In the following, we focus on stable zones


inlier_mask_srtm = ~forest_outlines.create_mask(dem_srtm)
inlier_mask_srtm = inlier_mask_srtm & ~glacier_outlines.create_mask(dem_srtm)
dem_srtm.data.mask = dem_srtm.data.mask | ~inlier_mask_srtm.data.data # In the following, we focus on stable zones


#%% 2- Coregistration - srtm (low) compared with pleiades (ref)

# Nuthkaab coregistration
nuthkaab = xdem.coreg.NuthKaab()
nuthkaab.fit(dem_pl, dem_srtm_proj_pl, inlier_mask=inlier_mask_pl)
dem_srtm_coreg_proj_pl = nuthkaab.apply(dem_srtm_proj_pl)
nuthkaab.fit(dem_pl, dem_srtm, inlier_mask=inlier_mask_pl)
dem_srtm_coreg = nuthkaab.apply(dem_srtm)



# Nuthkaab coregistration
nuthkaab = xdem.coreg.NuthKaab()
nuthkaab.fit(dem_srtm, dem_pl_proj_srtm, inlier_mask=inlier_mask_srtm)
dem_pl_coreg_proj_srtm = nuthkaab.apply(dem_pl_proj_srtm)

# Tilt coregistration # Not pertinent to these data
# tilt = xdem.coreg.Tilt()
# tilt.fit(dem_pl, dem_srtm, inlier_mask=inlier_mask)
# dem_srtm = tilt.apply(dem_srtm)

# Backup to make room for memory
srtm_coreg_path = '../results/pleiades_srtm/dem_srtm_coreg_proj_pl.tif' 
dem_srtm_coreg_proj_pl.save(srtm_coreg_path)
dem_srtm_coreg_proj_pl = xdem.DEM(srtm_coreg_path).astype(np.float32)

srtm_coreg_path = '../results/pleiades_srtm/dem_srtm_coreg.tif' 
dem_srtm_coreg.save(srtm_coreg_path)

pl_coreg_path = '../results/pleiades_srtm/dem_pl_coreg_proj_srtm.tif' 
dem_pl_coreg_proj_srtm.save(pl_coreg_path)
dem_pl_coreg_proj_srtm   = xdem.DEM(pl_coreg_path).astype(np.float32)


# Export differences of elevation
diff_pl_srtm_proj_pl = dem_pl - dem_srtm_coreg_proj_pl
diff_pl_srtm_proj_pl_path = '../results/pleiades_srtm/diff_pl_srtm_proj_pl_average.tif' 
diff_pl_srtm_proj_pl.save(diff_pl_srtm_proj_pl_path)

diff_pl_srtm_proj_srtm = dem_pl_coreg_proj_srtm - dem_srtm
diff_pl_srtm_proj_srtm_path = '../results/pleiades_srtm/diff_pl_srtm_proj_srtm_average.tif' 
diff_pl_srtm_proj_srtm.save(diff_pl_srtm_proj_srtm_path)


#%% 3- Calculate TPI and cuvrature
# ws_tpi = 3
# TPI_srtm_ws3 = xdem.terrain.get_terrain_attribute(dem_srtm, attribute='topographic_position_index',window_size=ws_tpi)
# TPI_srtm_ws3.save('../results/pleiades_srtm/TPI_srtm_ws3.tif' )

# TPI_pl_ws3 = xdem.terrain.get_terrain_attribute(dem_pl, attribute='topographic_position_index',window_size=ws_tpi)
# TPI_pl_ws3.save('../results/pleiades_srtm/TPI_pl_ws3.tif' )

# ws_tpi = 11
# TPI_srtm_ws11 = xdem.terrain.get_terrain_attribute(dem_srtm, attribute='topographic_position_index',window_size=ws_tpi)
# TPI_srtm_ws11.save('../results/pleiades_srtm/TPI_srtm_ws11.tif' )

# TPI_pl_ws11 = xdem.terrain.get_terrain_attribute(dem_pl, attribute='topographic_position_index',window_size=ws_tpi)
# TPI_pl_ws11.save('../results/pleiades_srtm/TPI_pl_ws11.tif' )

# ws_tpi = 13
# TPI_pl_ws13 = xdem.terrain.get_terrain_attribute(dem_pl, attribute='topographic_position_index',window_size=ws_tpi)
# TPI_pl_ws13.save('../results/pleiades_srtm/TPI_pl_ws13.tif' )

# ws_tpi = 15
# TPI_pl_ws15 = xdem.terrain.get_terrain_attribute(dem_pl, attribute='topographic_position_index',window_size=ws_tpi)
# TPI_pl_ws15.save('../results/pleiades_srtm/TPI_pl_ws15.tif' )

# ws_tpi = 17
# TPI_pl_ws17 = xdem.terrain.get_terrain_attribute(dem_pl, attribute='topographic_position_index',window_size=ws_tpi)
# TPI_pl_ws17.save('../results/pleiades_srtm/TPI_pl_ws17.tif' )

# ws_tpi = 33
# TPI_pl_ws33 = xdem.terrain.get_terrain_attribute(dem_pl, attribute='topographic_position_index',window_size=ws_tpi)
# TPI_pl_ws33.save('../results/pleiades_srtm/TPI_pl_ws33.tif' )



#%% 4- Correction
sampling_methode = 'cubic'
tpi_size         = 11  #(for cubic_spline : tpi_size_opti=5 for res = 30m ; tpi_size_opti=33 for res=5m )

dem_corr, terrain_attribute_df, params, df_nmad = cr.correction_terrain_attribute_interv(dem_pl, 
                                    dem_srtm_coreg, 
                                    resampling_method=sampling_methode, 
                                    terrain_attribute_method ='topographic_position_index', 
                                    tpi_size=tpi_size,
                                    save=True,
                                    savepath='../results/pleiades_srtm/corr',
                                    strategy='downscaling',
                                    print_statistics = True, 
                                    display_2dbinning=True,
                                    display_dhanalyse=True,
                                    display_dhmap=False)


# #%% Evaluate different resampling methods
# strategies = ['downscaling', 'upscaling']
# resampling_methods = ['nearest','bilinear','average','lanczos','cubic','cubic_spline']

# df_opti_resamp = pd.DataFrame(columns=resampling_methods, index = strategies) #recording pre-correction statistics
# df_opti_after = pd.DataFrame(columns=resampling_methods, index = strategies) #recording post-correction statistics


# for strategy in strategies:
#     for resamp in resampling_methods:
#         dem_low_corr, terrain_attribute_df, params,df_nmad = cr.correction_terrain_attribute_interv(dem_pl, 
#                                         dem_srtm_coreg, 
#                                         resampling_method=resamp, 
#                                         display_2dbinning=False,
#                                         display_dhanalyse = False,
#                                         display_dhmap     = False,
#                                         terrain_attribute_method ='topographic_position_index',
#                                         tpi_size  = tpi_size,
#                                         strategy = strategy,
#                                         print_statistics = False)
#         df_opti_resamp.loc[strategy, resamp] = float(df_nmad['nmad_bef'])
#         df_opti_after.loc[strategy, resamp] = float(df_nmad['nmad_aft'])

# df_opti_resamp.to_csv('../results/optimal_sampling/'+'Pl_SRTM_NMAD_bef.csv')
# df_opti_after.to_csv('../results/optimal_sampling/'+'Pl_SRTM_NMAD_aft.csv')


#%% Evaluate different terrain attributes, fixed upscaling strategy
resampling_methods = ['nearest','bilinear','average','lanczos','cubic','cubic_spline']
terrain_attribute_method = ["planform_curvature","profile_curvature",
                            "curvature","maximum_curvature","topographic_position_index"]

df_opti_resamp = pd.DataFrame(columns=resampling_methods, index = terrain_attribute_method) #recording pre-correction statistics
df_opti_after = pd.DataFrame(columns=resampling_methods, index = terrain_attribute_method) #recording post-correction statistics


for terrain_attribute in terrain_attribute_method:
    for resamp in resampling_methods:
        dem_low_corr, terrain_attribute_df, params,df_nmad = cr.correction_terrain_attribute_interv(dem_pl, 
                                        dem_srtm_coreg, 
                                        resampling_method=resamp, 
                                        display_2dbinning=False,
                                        display_dhanalyse = False,
                                        display_dhmap     = False,
                                        terrain_attribute_method = terrain_attribute,
                                        tpi_size  = tpi_size,
                                        strategy = 'upscaling',
                                        print_statistics = False)
        df_opti_resamp.loc[terrain_attribute, resamp] = float(df_nmad['nmad_bef'])
        df_opti_after.loc[terrain_attribute, resamp] = float(df_nmad['nmad_aft'])

df_opti_resamp.to_csv('../results/optimal_terrain_parameter/'+'Pl_SRTM_NMAD_bef_upscaling_strategy.csv')
df_opti_after.to_csv('../results/optimal_terrain_parameter/'+'Pl_SRTM_NMAD_aft_upscaling_strategy.csv')

#%% Evaluate different terrain attributes, fixed downscaling strategy
resampling_methods = ['nearest','bilinear','average','lanczos','cubic','cubic_spline']
terrain_attribute_method = ["planform_curvature","profile_curvature",
                            "curvature","maximum_curvature","topographic_position_index"]

df_opti_resamp = pd.DataFrame(columns=resampling_methods, index = terrain_attribute_method) #recording pre-correction statistics
df_opti_after = pd.DataFrame(columns=resampling_methods, index = terrain_attribute_method) #recording post-correction statistics


for terrain_attribute in terrain_attribute_method:
    for resamp in resampling_methods:
        dem_low_corr, terrain_attribute_df, params,df_nmad = cr.correction_terrain_attribute_interv(dem_pl, 
                                        dem_srtm_coreg, 
                                        resampling_method=resamp, 
                                        display_2dbinning=False,
                                        display_dhanalyse = False,
                                        display_dhmap     = False,
                                        terrain_attribute_method = terrain_attribute,
                                        tpi_size  = tpi_size,
                                        strategy = 'downscaling',
                                        print_statistics = False)
        df_opti_resamp.loc[terrain_attribute, resamp] = float(df_nmad['nmad_bef'])
        df_opti_after.loc[terrain_attribute, resamp] = float(df_nmad['nmad_aft'])

df_opti_resamp.to_csv('../results/optimal_terrain_parameter/'+'Pl_SRTM_NMAD_bef_downscaling_strategy.csv')
df_opti_after.to_csv('../results/optimal_terrain_parameter/'+'Pl_SRTM_NMAD_aft_downscaling_strategy.csv')

# #%% 5- Correction on glacier
# pl_coreg_path = '../data/Pleiades_srtm/Pleiades_Mont-Blanc_2017-10-25_DEM_5m.tif' 

# dem_pl   = xdem.DEM(pleiades_path).astype(np.float32)
# dem_pl= dem_pl.reproject(res = res, crs=ROI_pl_srtm.crs, resampling = sampling_methode)
# dem_pl.crop(ROI_pl_srtm,inplace=True)

# dem_srtm    = dem_srtm.reproject(ref = dem_pl, resampling = sampling_methode)  

# # Calculate TPI of DEM_er
# TPI_er = xdem.terrain.get_terrain_attribute(dem_srtm, 
#                                             attribute='topographic_position_index',
#                                             edge_method='nearest',
#                                             fill_method='median',
#                                             window_size=tpi_size)

# # Model of error
# err = cr.model_func(TPI_er.data.data, *params)
# err=np.nan_to_num(err, nan=0) # Transforms the nan of the err matrix into 0

# dem_srtm_corr = dem_srtm.copy(new_array = dem_srtm.data.data + err) # Creation of a corrected DEM compensating for the calculated error
# dem_srtm_corr.data.mask = dem_srtm.data.mask # Copy of original mask


# #%% 6- Plot Glacier

# ROI_3857 = gu.Vector(roi_pl_srtm_path).reproject(crs=rasterio.crs.CRS.from_epsg(3857))
# # this link of otho no longer seems to work
# ign_url = "https://wxs.ign.fr/ortho/geoportail/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=ORTHOIMAGERY.ORTHOPHOTOS&STYLE=normal&TILEMATRIXSET=PM&FORMAT=image/jpeg&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}"

# ign_url = "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png" # backup link

# glacier_mask = glacier_outlines.create_mask(dem_pl)

# dem_pl.data.mask = dem_pl.data.mask | ~glacier_mask.data.data 

# # dh on glacier
# dh_glace_before = dem_pl - dem_srtm
# dh_glace_after  = dem_pl - dem_srtm_corr
# corr_map = dh_glace_before -dh_glace_after 

# dh_glace_before = dh_glace_before.reproject(crs=rasterio.crs.CRS.from_epsg(3857))
# dh_glace_after  = dh_glace_after.reproject(crs=rasterio.crs.CRS.from_epsg(3857))
# corr_map        = corr_map.reproject(crs=rasterio.crs.CRS.from_epsg(3857))

# fig, axs  = plt.subplots(1, 3, figsize=(15,5))
# # Plot with a background map 
# for i in range (3):
#     axs[i].set_xlim(ROI_3857.total_bounds[0], ROI_3857.total_bounds[2])
#     axs[i].set_ylim(ROI_3857.total_bounds[1], ROI_3857.total_bounds[3])
#     ctx.add_basemap(axs[i], source=ign_url)
#     im = axs[i].get_images()
#     im[0].set_alpha(0.9)

# vmin_max = 2

# # ax[0] dh glacier before correction
# dh_glace_before.plot(ax=axs[0],vmin=-vmin_max,vmax=vmin_max,cmap='coolwarm_r')
# dh_mean_bef = np.mean(dh_glace_before.data)
# txt_nmad_bef = f'dh mean = {dh_mean_bef*100:.0f} cm'

# axs[0].text(0.987, 0.99, txt_nmad_bef, 
#     horizontalalignment='right', verticalalignment='top', 
#     transform=axs[0].transAxes, fontsize=16, color='black',
#     bbox=dict(facecolor='white', edgecolor='black', linewidth=1.3, boxstyle='round,pad=0.3'))  
# axs[0].tick_params(axis='both', labelsize=14)

# # ax[1] dh glacier after correction
# dh_mean_aft= np.mean(dh_glace_after.data)
# txt_nmad_aft = f'dh mean = {dh_mean_aft*100:.0f} cm'
# dh_glace_after.plot(ax=axs[1],vmin=-vmin_max,vmax=vmin_max,cmap='coolwarm_r')
# axs[1].text(0.987, 0.99, txt_nmad_aft, 
#     horizontalalignment='right', verticalalignment='top', 
#     transform=axs[1].transAxes, fontsize=16, color='black',
#     bbox=dict(facecolor='white', edgecolor='black', linewidth=1.3, boxstyle='round,pad=0.3'))  
# axs[1].tick_params(axis='both', labelsize=14)

# # ax[2] map of correction on glacier
# corr_map.plot(ax=axs[2],vmin=-1,vmax=1,cmap='PuOr')
# axs[2].tick_params(axis='both', labelsize=14)
# plt.tight_layout()

# plt.show()

# print ('Before =', txt_nmad_bef) 
# print('After = ',txt_nmad_aft)
# print (f'Avg dif. of dh   = {(dh_mean_bef-dh_mean_aft)*100:.0f} cm')

