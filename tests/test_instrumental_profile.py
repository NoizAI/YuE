from yue2.protocol import GenerationConfig, Sampling
from yue2.service import instrumental_plan_sampling


def test_profile_and_original_defaults():
    base = dict(stage='plan', cot='melody', abc=None,
                lyrics='[Intro]\n\n[Verse]\n\n[Chorus]\n\n[Outro]\n',
                style='warm piano, Instrumental, no vocals, no singing, no choir, no spoken words')
    selected = instrumental_plan_sampling(base)
    assert Sampling(**selected).penalty_window == 180
    assert selected['temperature'] == .9
    assert selected['max_tokens'] == 4096
    for change in ({'cot':'full'}, {'cot':'off'}, {'stage':'audio'},
                   {'abc':'X:1'}, {'lyrics':'[Verse]\nSing my words'},
                   {'style':'piano vocal song'}):
        assert instrumental_plan_sampling({**base, **change}) is None
    defaults = GenerationConfig()
    assert defaults.abc == Sampling(.7,.9,30,1.005,100,32,4096)
    assert defaults.semantic == Sampling()
