# UTILITY FUNCTIONS

'''
Contains internal utility functions
facilitating internal conflicts resolution,
with internal variable checks
'''

def cardinality_check(target_column) -> bool:
    '''Runs simple total unique elements with total data length '''
    total_length = len(target_column)
    return (target_column.nunique() / total_length == 1.0)
