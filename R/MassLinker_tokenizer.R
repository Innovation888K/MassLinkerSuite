# MassLinker tokenization script for LC-MS raw files.
#
# This script converts raw LC-MS files into MassLinker tokenized Excel outputs.
# For each input file, the script maps MS peaks to KEGG-associated compound
# m/z windows, constructs intensity traces along the retention-time axis, and
# fits each trace with a fixed number of radial basis functions (RBFs).
#
# The output for each sample is an Excel workbook. Each worksheet corresponds
# to one KEGG pathway, and each compound-associated feature is represented by
# RBF-derived parameters: weights, centers, and sigmas.
#
# Command-line arguments:
#   args[1] : work_dir
#       Directory containing raw LC-MS files.
#   args[2] : outputs
#       Output directory for MassLinker tokenized Excel files.
#   args[3] : pol
#       Ionization polarity. Supported values are "positive" and "negative".
#   args[4] : root
#       Root directory containing compound/pathway annotations and RBF_fit.R.
#   args[5] : group
#       Optional. MS-DIAL-style grouping of related ions, "true" or "false".
#       Default is "false", which keeps the single-ion representation.
#   args[6] : profile_align
#       Optional. Peak-shape based retention-time alignment, "true" or "false".
#       Default is "true".

args <- commandArgs(trailingOnly = TRUE)
work_dir <- args[1] 
outputs=args[2]
pol=args[3]

# Optional initial polarity argument retained for compatibility.
# pol_init=args[4]

# Example filename retained for debugging.
# file_name="QCP11.mzXML"

# Print polarity for debugging if needed.
# print(pol)

root=args[4]

# Optional encoder parameters. Calls that pass only the four positional
# arguments keep the defaults, so both parameters stay optional.
group = if (length(args) >= 5) tolower(args[5]) == "true" else FALSE
profile_align = if (length(args) >= 6) tolower(args[6]) == "true" else TRUE

# Resolve the paths once, because the file loop changes the working directory.
work_dir = normalizePath(work_dir, mustWork = TRUE)
root = normalizePath(root, mustWork = TRUE)
dir.create(outputs, showWarnings = FALSE, recursive = TRUE)
outputs = normalizePath(outputs, mustWork = TRUE)

# Mass differences of related ions relative to the protonated molecule in
# positive mode and relative to the deprotonated molecule in negative mode.
RELATED_ION_SHIFTS_POSITIVE = c(1.00335483507, 2.00670967014, 21.9819440122,
                                 37.9558816981, 17.0265486001, -18.0105646863)
RELATED_ION_SHIFTS_NEGATIVE = c(1.00335483507, 2.00670967014, 35.9766777, 79.9261627,
                                 46.0054785, 60.0211274, 62.9956364, 21.9819440122,
                                 37.9558816981, -18.0105646863, -43.9898292)
GROUP_PPM = 15
GROUP_RT_TOL = 6

# Sum the trace of every related-ion window into the compound trace when the
# related ion co-elutes with the compound. Windows are taken at the compound
# reference m/z shifted by the related-ion mass difference, and co-elution is
# the distance between the two apex retention times.
add_related_ion_signals = function(mz_zip_frame, peaks, rt_raw, compound_detail, shifts) {
  for (j in seq_len(ncol(mz_zip_frame))) {
    compound_trace = mz_zip_frame[, j]

    # A compound without signal has no related ion to group.
    if (sum(compound_trace) == 0) {
      next
    }

    reference_mz = (compound_detail$mz_min[j] + compound_detail$mz_max[j]) / 2
    apex = which.max(compound_trace)

    for (shift in shifts) {
      target_mz = reference_mz + shift
      tol = target_mz * GROUP_PPM / 1e6

      related_trace = vapply(peaks, function(x) {
        x = data.frame(x)
        keep = x[x[, 1] < target_mz + tol & x[, 1] > target_mz - tol, ]
        sum(keep$intensity[keep$intensity > 1000])
      }, numeric(1))

      if (sum(related_trace) == 0) {
        next
      }

      if (abs(rt_raw[which.max(related_trace)] - rt_raw[apex]) > GROUP_RT_TOL) {
        next
      }

      compound_trace = compound_trace + related_trace
      mz_zip_frame[, j] = compound_trace
    }
  }

  return(mz_zip_frame)
}

# Process each raw LC-MS file in the working directory. The retention-time
# sidecars written by the augmentation are not raw files and are skipped.
for (f in list.files(work_dir)) {
  if (grepl("\\.rt\\.json$", f)) {
    next
  }

  file_name=file.path(work_dir,f)

  # Load compound annotation and KEGG pathway metadata.
  load(file=file.path(root,"compounds_detail_res.Rda"))
  load(file=file.path(root,"kegg_pathways.Rda"))
  load(file=file.path(root,"kegg_pathways_id.Rda"))

  # Load the RBF fitting function.
  source(file.path(root,"RBF_fit.R"))

  output_folder=paste0(outputs)

  # Adjust m/z windows according to ionization polarity.
  # Positive mode adds proton mass; negative mode subtracts proton mass.
  if(pol=="positive"){
    compounds_detail_res$mz_min=compounds_detail_res$mz_min+1.007825
    compounds_detail_res$mz_max=compounds_detail_res$mz_max+1.007825
  }else if(pol=="negative"){
    compounds_detail_res$mz_min=compounds_detail_res$mz_min-1.007825
    compounds_detail_res$mz_max=compounds_detail_res$mz_max-1.007825
  }
  
  if(!dir.exists(output_folder)){
    dir.create(output_folder, showWarnings = FALSE)
  }

  setwd(output_folder)

  # Open the raw MS file and read MS data in on-disk mode.
  file1=mzR::openMSfile(file_name)
  file2=
    MSnbase::readMSData(
      files = file_name,
      msLevel. = NULL,
      mode = "onDisk",
      verbose = TRUE
    )

  # Extract peak lists and retention times.
  peaks = ProtGenerics::peaks(object = file1)
  rt = ProtGenerics::rtime(object = file2)

  # Raw retention times are kept for the co-elution test of the grouping option.
  rt_raw = rt

  # Retention-time perturbation stored by the augmentation. With the
  # profile-based alignment it is applied to the fitted centres after fitting,
  # because a shift written into the raw scans would be removed by the
  # alignment.
  sidecar_shift_set = FALSE
  center_shift = 0
  sidecar = paste0(file_name, ".rt.json")
  if (profile_align && file.exists(sidecar)) {
    sidecar_text = paste(readLines(sidecar, warn = FALSE), collapse = " ")
    matched = regmatches(
      sidecar_text,
      regexpr("\"shift_seconds\"[[:space:]]*:[[:space:]]*[-+0-9.eE]+", sidecar_text)
    )
    if (length(matched) == 1) {
      shift_seconds = as.numeric(sub(".*:[[:space:]]*", "", matched))
      rt_span = max(rt_raw) - min(rt_raw)
      if (is.finite(shift_seconds) && rt_span > 0) {
        center_shift = shift_seconds * 1800 / rt_span
        sidecar_shift_set = TRUE
      }
    }
  }

  # Normalize retention time to a 0-1800 scale. The peak-shape based alignment
  # uses the min/max span of the run, which keeps the fitted centres comparable
  # across runs with different acquisition durations.
  if (profile_align) {
    rt=(rt-min(rt))/(max(rt)-min(rt))*1800
  } else {
    rt=(rt-rt[1])/rt[length(rt)]*1800
  }

  # Optional retention-time orientation correction retained for compatibility.
  # if(pol_init=="High"){
  #   rt=rt
  # }else if(pol_init=="Low"){
  #   rt=1800-rt
  # }

  rm(list=c("file1", "file2"))

  
  # Iterate through all KEGG pathways and build RBF-derived token features.
  pb <- txtProgressBar(style = 3)
  pathway_zip=lapply(1:length(kegg_pathways),function(i){
    setTxtProgressBar(pb, i / length(kegg_pathways))

    pathway_compounds=kegg_pathways[[i]]

    # Select pathway compounds that have available compound-detail annotations.
    pathway_compounds_detail=pathway_compounds[,1][pathway_compounds[,1]%in%compounds_detail_res$id]
    pathway_compounds_detail_res=compounds_detail_res[pathway_compounds_detail,]

    # Construct intensity traces for all compounds in the current pathway.
    mz_zip=lapply(1:length(peaks),function(k){
      x=peaks[[k]]
      ret=list()
      x=data.frame(x)

      if(nrow(pathway_compounds_detail_res)>0){
        for (j in 1:nrow(pathway_compounds_detail_res)) {
          temp_detail_res=pathway_compounds_detail_res[j,]

          # Select peaks within the compound-specific m/z window and sum
          # high-intensity signals.
          temp_peaks=x[x[,1]<temp_detail_res$mz_max&x[,1]>temp_detail_res$mz_min,]
          ret[[j]]=sum(temp_peaks$intensity[temp_peaks$intensity>1000])
        }
      }
      
      return(do.call(cbind,ret))
    })

    mz_zip_frame=data.frame(do.call(rbind,mz_zip))

    # Optional MS-DIAL-style grouping of related ions, disabled by default.
    if (group && ncol(mz_zip_frame) > 0) {
      shifts = if (pol == "positive") RELATED_ION_SHIFTS_POSITIVE else RELATED_ION_SHIFTS_NEGATIVE
      mz_zip_frame = add_related_ion_signals(mz_zip_frame, peaks, rt_raw,
                                             pathway_compounds_detail_res, shifts)
    }

    # Optional intermediate saving retained for compatibility.
    # save(mz_zip_frame,file=paste0(paste0(output_folder,"\\mz_zip\\"),kegg_pathways_id[i],"_mz_zip.Rda"))

    x=rt

    if(ncol(mz_zip_frame)>0){
      zipped_MSI_Image=do.call(cbind,lapply(1:ncol(mz_zip_frame),function(j){
        y=mz_zip_frame[,j]

        # Fit the chromatographic intensity trace using 20 RBF components.
        # if(sum(y)==0){
        #   rbf_model=list(centers=0,weights=0,sigma=0)
        # }else{
          rbf_model=rbf_fit(x,y,20,30,c(5,60),max_iterations = 10)

        # Apply the augmentation shift to the fitted centres.
        if (sidecar_shift_set) {
          rbf_model[["centers"]] = rbf_model[["centers"]] + center_shift
        }
        # }

        rbf_model[["centers"]]=data.frame(rbf_model[["centers"]])
        rbf_model[["weights"]]=data.frame(rbf_model[["weights"]])
        rbf_model[["sigma"]]=data.frame(rbf_model[["sigma"]])

        # Combine RBF parameters into one feature block.
        ret=do.call(cbind,rbf_model)

        # Original column-name construction retained for compatibility.
        # colnames(ret)=paste0(kegg_pathways_id[i],"_",pathway_compounds_detail[i],"_",c("weights",'centers','sigmas'))

        # Earlier outputs used incorrect annotation indexing; only labels were affected.
        colnames(ret)=paste0(kegg_pathways_id[i],"_",pathway_compounds_detail[j],"_",c("weights",'centers','sigmas'))

        return(ret)
      }))

      return(zipped_MSI_Image)
    }

    return(NA)
  })
  
  # Derive the sample name from the raw file name.
  f_name=basename(file_name)
  f_name=strsplit(f_name,"\\.")[[1]][1]

  # Create one output folder per sample.
  dir.create(file.path(output_folder,f_name), showWarnings = FALSE)
  setwd(file.path(output_folder,f_name))
  
  # Save tokenized pathway-level features into an Excel workbook.
  wb <- openxlsx::createWorkbook()

  for (i in 1:271) {
    openxlsx::addWorksheet(wb, kegg_pathways_id[i])
    openxlsx::writeData(wb, sheet = i, pathway_zip[[i]])
  }

  openxlsx::saveWorkbook(wb, file = paste0(f_name, '.xlsx'), overwrite = TRUE)
}
