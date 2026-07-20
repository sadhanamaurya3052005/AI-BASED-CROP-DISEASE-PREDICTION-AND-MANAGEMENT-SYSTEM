import app as a
c = a.app.test_client()

routes = ['/login', '/register', '/admin/login', '/home']
for r in routes:
    print(r, '->', c.get(r).status_code)

# Register new user
r = c.post('/register', data={'name':'Test Farmer','email':'test@farm.com','password':'test123','phone':'9999999999','location':'Punjab'}, follow_redirects=False)
print('Register POST ->', r.status_code, '| Redirect to:', r.headers.get('Location',''))

# Login with that user
r2 = c.post('/login', data={'email':'test@farm.com','password':'test123'}, follow_redirects=False)
print('User Login POST ->', r2.status_code, '| Redirect to:', r2.headers.get('Location',''))

# Wrong password
r3 = c.post('/login', data={'email':'test@farm.com','password':'wrongpass'}, follow_redirects=False)
print('Wrong Password ->', r3.status_code)

# Admin login
r4 = c.post('/admin/login', data={'username':'admin','password':'admin123'}, follow_redirects=False)
print('Admin Login POST ->', r4.status_code, '| Redirect to:', r4.headers.get('Location',''))

# Admin dashboard without session (should redirect)
c2 = a.app.test_client()
r5 = c2.get('/admin/dashboard', follow_redirects=False)
print('Dashboard without auth ->', r5.status_code, '| Redirect to:', r5.headers.get('Location',''))
