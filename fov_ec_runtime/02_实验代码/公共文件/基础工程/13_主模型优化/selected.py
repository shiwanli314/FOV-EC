from conditional import score
POLICY='mass_local'
CONFIG=(.5,'survival',1.,'smooth')
def terminal(obs,scale,forecast):
    return score(obs,scale,forecast,CONFIG)
