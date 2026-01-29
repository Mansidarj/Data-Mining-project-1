import pandas as pd
import sys
import time
from mlxtend.frequent_patterns import apriori, association_rules

def apriori_rule_generation(df, minsuppc, minconf):
    #Create initial timestamp for running Apriori
    apriori_start_time = time.time()
    #Run Apriori to get frequent itemsets
    df_frequent_itemsets = apriori(df, min_support=minsuppc/len(df), use_colnames=True)
    #Calculate total Apriori execution time
    apriori_total_time = time.time() - apriori_start_time
    #Add Column that specifies the amount of items in the each frequent itemset
    df_frequent_itemsets['itemset_length'] = df_frequent_itemsets['itemsets'].apply(lambda x: len(x))

    #Check if rule generation is required
    if minconf != -1:
        #Create initial timestamp for generating association rules
        association_rules_start_time = time.time()
        #Generate association rules to get frequent itemsets
        rules = association_rules(df_frequent_itemsets, metric="confidence", min_threshold=minconf)
        #Calculate total association rules execution time
        association_rules_total_time = time.time() - association_rules_start_time
        return df_frequent_itemsets, apriori_total_time, rules, association_rules_total_time
    #Return none if not applicable
    return df_frequent_itemsets, apriori_total_time, None, None

def save_frequent_itemsets(df_frequent_itemsets, output_file, length):
    with open(output_file, 'w') as f:
        #Print dataframe by row
        for _, row in df_frequent_itemsets.iterrows():
            #Concatenate items, separeted by a space
            itemset = ' '.join(str(item) for item in row['itemsets'])
            f.write(f"{itemset}|{int(row['support'] * length)}\n")
        f.close()

def save_rules(df_rules, output_file, length):
    with open(output_file, 'w') as f:
        #Print dataframe by row
        for _, row in df_rules.iterrows():
            #Create left hand side of the rule
            lhs = ' '.join(str(item) for item in row['antecedents'])
            #Create right hand side of the rule
            rhs = ' '.join(str(item) for item in row['consequents'])
            f.write(f"{lhs}|{rhs}|{int(row['support'] * length)}|{round(float(row['confidence']),4)}\n")
        f.close()

def save_info(minsuppc, minconf, input_file, number_items, number_transactions, length_longest_transaction, df_frequent_itemsets, df_rules, output_file, itemsets_seconds, rules_seconds):
    with open(output_file, 'w') as f:
        number_high_confidence_rules = "N/A"
        rule_highest_confidence = "N/A"
        seconds_confident_rules = "N/A"
        #Check if we have to overwrite the previous variables
        if df_rules is not None:
            number_high_confidence_rules = str(len(df_rules))
            #Create a Dataframe that only has the highest confidence rule
            df_highest_confidence = df_rules.sort_values(by=['confidence'], ascending=False).head(1)
            for _, row in df_highest_confidence.iterrows():
                #Create left hand side of the rule
                lhs = ' '.join(str(item) for item in row['antecedents'])
                #Create rigth hand side of the rule
                rhs = ' '.join(str(item) for item in row['consequents'])
            rule_highest_confidence = f"{lhs}|{rhs}"
            seconds_confident_rules = str(round(rules_seconds,4))
        f.write(f"minsuppc: {minsuppc}\n")
        f.write(f"minconf: {minconf}\n")
        f.write(f"input file: {input_file}\n")
        f.write(f"Number of items: {number_items}\n")
        f.write(f"Number of transactions: {number_transactions}\n")
        f.write(f"The length of the longest transaction: {length_longest_transaction}\n")
        #Group by itemset_length and sum the instances of each length
        df_itemset_count = df_frequent_itemsets.groupby('itemset_length', as_index=False).size()
        df_itemset_count.columns = ['itemset_length', 'count']
        #Print dataframe by row
        for _, row in df_itemset_count.iterrows():
            f.write(f"Number of frequent {row['itemset_length']}-itemsets: {row['count']}\n")
        f.write(f"Total number of frequent itemsets: {len(df_frequent_itemsets)}\n")
        f.write(f"Number of high-confidence rules: {number_high_confidence_rules}\n")
        f.write(f"The rule with the highest confidence: {rule_highest_confidence}\n")
        f.write(f"Time in seconds to find the frequent itemsets: {str(round(itemsets_seconds,4))}\n")
        f.write(f"Time in seconds to find the confident rules: {seconds_confident_rules}\n")
        f.close()

#Obtain first command line argument value
try : 
   minsuppc = int(sys.argv[1])
   if (minsuppc <= 0):
      sys.exit('First argument (minsuppc) must be greater than 0')
except ValueError  :
   sys.exit("First argument (minsuppc) must be an integer")

#Obtain second command line argument value
try : 
   minconf = float(sys.argv[2])
   if (minconf <= 0 and minconf != -1):
      sys.exit('Second argument (minconf must be greater than 0 or equal to -1)')
except ValueError  :
   print("Second argument must be a number")

#Obtain third command line argument value
input_file = sys.argv[3]
if (not input_file.endswith('.txt')):
    sys.exit('input_file name must end in .txt')

#Read input file and store its data in a Pandas Dataframe
try:
    df_input = pd.read_csv(input_file, sep=" ", header=None)
except FileNotFoundError:
    sys.exit(f"File \"{input_file}\" not found in current directory.")

#Fix dataframe column names
df_input.columns = ["transaction_id", "item_id"]
#Transform item_id to string
df_input['item_id'] = df_input['item_id'].astype(str)
#Group items by transaction
df_grouped = df_input.groupby('transaction_id', as_index=False).agg(items=('item_id', ','.join))
#Calculate amount of items per transaction
df_grouped['transaction_length'] = df_grouped['items'].apply(lambda x: len(x))
#Create One-hot encoded transactions dataframe
df_boolean_encoded = pd.crosstab(df_input['transaction_id'], df_input['item_id']) > 0
#Generate itemsets and association rules
df_frequent_itemsets, apriori_seconds, df_rules, association_rules_seconds = apriori_rule_generation(df_boolean_encoded, minsuppc, minconf)

team_id = "08"
#Save items file
itemsets_output_file = f"items{team_id}.txt"
save_frequent_itemsets(df_frequent_itemsets, itemsets_output_file, len(df_boolean_encoded))
print(f"Frequent itemsets have been saved to {itemsets_output_file}")
#Check if rules were created and save rules file
if df_rules is not None:
    rules_output_file = f"rules{team_id}.txt"
    save_rules(df_rules,rules_output_file,len(df_boolean_encoded))
    print(f"High confidence rules have been saved to {rules_output_file}")
#save info file
info_output_file = f"info{team_id}.txt"
save_info(minsuppc, minconf, input_file, df_boolean_encoded.shape[1]-1, len(df_grouped), df_grouped['transaction_length'].max(),df_frequent_itemsets, df_rules, info_output_file, apriori_seconds, association_rules_seconds)
print(f"General information has been saved to {info_output_file}")

print("team08.py process finished!")