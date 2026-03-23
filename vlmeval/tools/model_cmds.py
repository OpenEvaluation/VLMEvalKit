import os
import click


@click.command()
@click.argument('category', type=click.Choice([
    'VLM', 'ULM', 'API']))
def MLIST(category):
    from vlmeval.config import supported_VLM, supported_ULM, supported_APIs
    if category == 'VLM':
        ret = [x for x in supported_VLM]
    elif category == 'ULM':
        ret = [x for x in supported_ULM]
    elif category == 'API':
        ret = [x for x in supported_APIs]
    print(' '.join(ret))
    return ret


@click.command()
def FLUSH():
    flush_sec_token()


def flush_sec_token():
    from vlmeval.smp.byted import get_service_account_jwt, get_user_jwt
    token = get_service_account_jwt()
    fname = os.environ.get("SEC_TOKEN_PATH", None)
    if token is not None and fname is not None:
        with open(fname, 'w') as f:
            f.write(token)
