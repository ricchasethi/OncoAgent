import pandas as pd
from .utils import remove_vial_number

def read_data(cancer_type:str) -> pd.DataFrame:
    """
    Read log2(TPM+1) expression and clinical data for a given cancer type from UCSC Xena"
    
    Args:
        cancer_type (str): The TCGA cancer type (e.g., "TCGA-GBM")
    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: A tuple containing the normalised expression DataFrame and clinical DataFrame
    """  
    url = f"https://gdc-hub.s3.us-east-1.amazonaws.com/download/{cancer_type}.star_tpm.tsv.gz"
    exp_df = pd.read_csv(url, sep="\t", compression="gzip")
    exp_df = exp_df.rename(columns={'Ensembl_ID': 'gene_id'})\
                    .set_index('gene_id')
    
    # remove vial number from sample_id
    exp_df.columns = [remove_vial_number(id) for id in exp_df.columns]
    # Transform dataframe to have samples as rows and genes as columns
    exp_df = exp_df.transpose()
    exp_df.index.name = 'sample_id'

    # get metadata data
    metadata_url = f"https://gdc-hub.s3.us-east-1.amazonaws.com/download/{cancer_type}.clinical.tsv.gz"
    metadata_df = pd.read_csv(metadata_url, sep="\t", compression="gzip")
    metadata_df = metadata_df[['sample', 'tissue_type.samples', 'age_at_diagnosis.diagnoses', 'gender.demographic']]\
    .rename(columns={'tissue_type.samples': 'tissue_type', 
                     'sample': 'sample_id',
                     'age_at_diagnosis.diagnoses': 'age',
                     'gender.demographic': 'gender'})
    # remove vial number from sample_id
    metadata_df['sample_id'] = metadata_df['sample_id']\
        .apply(lambda x: remove_vial_number(x))

    # get phenotype data with subtype annotations
    pheno_df = pd.read_csv(f"../data/{cancer_type}.pheno.tsv", sep="\t")
    pheno_df = pheno_df[['sampleID', 'GeneExp_Subtype']]
    pheno_df = pheno_df.rename(columns={'sampleID': 'sample_id', 'GeneExp_Subtype': 'subtype'})
    # remove vial number from sample_id
    pheno_df['sample_id'] = pheno_df['sample_id']\
        .apply(lambda x: remove_vial_number(x))
  
    # merge metadata with phenotype data
    metadata_df = metadata_df.merge(pheno_df, on='sample_id', how='inner')\
        .reset_index(drop=True)

    # drop duplicated samples/rows in metadata and expression dataframes
    metadata_df = metadata_df.drop_duplicates(subset='sample_id', keep='first')
    exp_df = exp_df[~exp_df.index.duplicated(keep='first')]

    # keep samples common to both expression and metadata dataframes
    common_samples = set(exp_df.index).intersection(set(metadata_df['sample_id']))
    exp_df = exp_df.loc[exp_df.index.isin(common_samples)]
    metadata_df = metadata_df.loc[metadata_df['sample_id'].isin(common_samples)]

    # merge metadata with expression data
    exp_df = pd.merge(metadata_df, exp_df, left_on='sample_id', right_index=True, how='inner')

    # drop NaN rows
    # TO DO: consider imputation instead of dropping samples with missing values
    exp_df = exp_df.dropna().set_index('sample_id')
    return exp_df

